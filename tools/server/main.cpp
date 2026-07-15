// façade server : API HTTP compatible OpenAI au-dessus de engine.h
//
//   POST /v1/chat/completions   {model?, messages[], stream?, max_tokens?}
//   GET  /health
//
// stateless : chaque requête envoie son historique complet, le serveur le
// rejoue (prefill rapide) puis génère. une requête à la fois (mutex).

#include "engine.h"

#include "httplib.h"
#include "nlohmann/json.hpp"

#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

using json = nlohmann::ordered_json;

// messages OpenAI -> paires {role, content} pour engine.format_prompt
static std::vector<std::pair<std::string, std::string>> parse_messages(const json & messages) {
    std::vector<std::pair<std::string, std::string>> out;
    for (const auto & m : messages) {
        out.emplace_back(m.value("role", ""), m.value("content", ""));
    }
    return out;
}

int main(int argc, char ** argv) {
    engine_params params;
    params.model_path = "../models/deepseek.gguf";
    const char * host = "127.0.0.1";
    int          port = 8080;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-m")        && i + 1 < argc) { params.model_path = argv[++i]; }
        else if (!strcmp(argv[i], "-c")   && i + 1 < argc) { params.n_ctx     = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "-ngl") && i + 1 < argc) { params.n_gpu     = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--host") && i + 1 < argc) { host = argv[++i]; }
        else if (!strcmp(argv[i], "--port") && i + 1 < argc) { port = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--kv-q8")) { params.kv_q8 = true; }
        else if (!strcmp(argv[i], "--temp") && i + 1 < argc) { params.temp = (float) atof(argv[++i]); }
        else if (!strcmp(argv[i], "--cpu-moe")) { params.cpu_moe = true; }
        else if (!strcmp(argv[i], "--moe-gpu") && i + 1 < argc) {
            i++;
            params.n_moe_gpu = !strcmp(argv[i], "auto") ? -1 : atoi(argv[i]);
        }
        else {
            fprintf(stderr, "usage: %s [-m model.gguf] [-c n_ctx] [--host H] [--port P] [--moe-gpu N|auto] [--cpu-moe] [--kv-q8] [--temp T]\n", argv[0]);
            return 1;
        }
    }

    Engine engine;
    if (!engine.load(params)) {
        return 1;
    }

    std::mutex engine_mutex; // une inférence à la fois

    httplib::Server srv;

    srv.Get("/health", [](const httplib::Request &, httplib::Response & res) {
        res.set_content("{\"status\":\"ok\"}", "application/json");
    });

    srv.Post("/v1/chat/completions", [&](const httplib::Request & req, httplib::Response & res) {
        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception & e) {
            res.status = 400;
            res.set_content(json{{"error", {{"message", e.what()}}}}.dump(), "application/json");
            return;
        }
        if (!body.contains("messages") || !body["messages"].is_array()) {
            res.status = 400;
            res.set_content(json{{"error", {{"message", "messages[] requis"}}}}.dump(), "application/json");
            return;
        }

        const std::string prompt = engine.format_prompt(parse_messages(body["messages"]));
        const bool stream = body.value("stream", false);

        std::lock_guard<std::mutex> lock(engine_mutex);

        if (stream) {
            // SSE : un chunk par morceau, puis [DONE]
            res.set_chunked_content_provider("text/event-stream",
                [&engine, prompt](size_t, httplib::DataSink & sink) {
                    auto send_piece = [&sink](const std::string & piece) {
                        const json chunk = {
                            {"object", "chat.completion.chunk"},
                            {"choices", {{
                                {"index", 0},
                                {"delta", {{"content", piece}}},
                            }}},
                        };
                        const std::string ev = "data: " + chunk.dump() + "\n\n";
                        sink.write(ev.data(), ev.size());
                    };
                    engine.generate(prompt, send_piece);

                    static const char done[] = "data: [DONE]\n\n";
                    sink.write(done, sizeof(done) - 1);
                    sink.done();
                    return true;
                });
            return;
        }

        std::string text;
        if (!engine.generate(prompt, [&text](const std::string & piece) { text += piece; })) {
            res.status = 500;
            res.set_content(json{{"error", {{"message", "generation failed"}}}}.dump(), "application/json");
            return;
        }

        const auto & st = engine.last_stats();
        const json out = {
            {"object", "chat.completion"},
            {"choices", {{
                {"index", 0},
                {"message", {{"role", "assistant"}, {"content", text}}},
                {"finish_reason", "stop"},
            }}},
            {"usage", {
                {"prompt_tokens", st.n_prompt},
                {"completion_tokens", st.n_gen},
                {"total_tokens", st.n_prompt + st.n_gen},
            }},
        };
        res.set_content(out.dump(), "application/json");
    });

    fprintf(stderr, "minimal-server: http://%s:%d (modèle %s)\n", host, port, params.model_path.c_str());
    if (!srv.listen(host, port)) {
        fprintf(stderr, "minimal-server: impossible d'écouter sur %s:%d\n", host, port);
        return 1;
    }
    return 0;
}
