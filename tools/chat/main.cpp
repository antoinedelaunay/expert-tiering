// façade CLI : chat interactif au-dessus de engine.h
//
// Mémoire longue durée, deux moitiés :
//  - lecture : rappel automatique au premier message (jugement binaire
//    par souvenir, grammaire contrainte) ;
//  - écriture : les conversations sont journalisées (~/.opti/transcripts),
//    et `--curate` (le « jardinier », à lancer quand le chat est fermé —
//    l'instance lock arbitre) juge chaque transcript, en extrait les faits
//    durables et les fusionne dans les souvenirs.
#include "engine.h"

#include <cctype>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <string>

static std::string transcripts_dir() {
    const char * home = getenv("HOME");
    return (home ? std::string(home) : ".") + "/.opti/transcripts";
}

// le jardinier mémoire : juge chaque transcript en attente (gate binaire),
// extrait les faits durables (grammaire NOM/TEXTE, fusion avec l'existant),
// puis archive le transcript dans done/. À lancer quand le chat est fermé.
static int run_curate(Engine & engine) {
    namespace fs = std::filesystem;
    const std::string dir = transcripts_dir(), done = dir + "/done";
    std::error_code ec;
    fs::create_directories(done, ec);

    // liste figée d'abord : on déplace les fichiers en cours de route
    std::vector<fs::path> pending;
    for (const auto & e : fs::directory_iterator(dir, ec)) {
        if (e.path().extension() == ".txt") pending.push_back(e.path());
    }

    int n_saved = 0;
    for (const auto & path : pending) {
        printf("── %s\n", path.filename().c_str());

        std::string content;
        if (FILE * f = fopen(path.c_str(), "rb")) {
            char buf[4096];
            size_t n;
            while ((n = fread(buf, 1, sizeof(buf), f)) > 0) content.append(buf, n);
            fclose(f);
        }
        // garde la fin si trop long (le contexte est borné) ; les faits
        // durables survivent rarement qu'en début de conversation
        constexpr size_t cap = 12000;
        if (content.size() > cap) content = content.substr(content.size() - cap);

        bool saved = false;
        if (content.size() >= 80) {
            engine.reset();
            // jugement binaire PAR CATÉGORIE — la forme fiable sur ce 16B :
            // un verdict global conclut « non » même quand sa REASON liste
            // des faits (même leçon que pour le choix de souvenir au rappel)
            static const char * CATS[] = {"identite", "preferences", "projets",
                                          "materiel", "faits_personnels"};
            std::string g = "root ::= \"REASON: \" [^\\n\\x00]*";
            for (const char * c : CATS) {
                g += std::string(" \"\\n") + c + ": \" (\"oui\" | \"non\")";
            }
            engine.set_grammar(g + "\n");
            std::string gate;
            engine.chat("Voici une conversation passée entre l'utilisateur et l'assistant :\n---\n"
                        + content + "\n---\n"
                        "Raisonne sur une ligne REASON:, puis pour chaque catégorie dis si "
                        "la conversation contient une information durable de ce type sur "
                        "l'utilisateur : identite, preferences, projets, materiel, "
                        "faits_personnels — « catégorie: oui » ou « catégorie: non ».",
                        [&](const std::string & p) { gate += p; });
            // un souvenir par catégorie jugée oui : la catégorie EST le nom
            // (taxonomie stable → la fusion est un simple écrasement guidé)
            for (const char * c : CATS) {
                if (gate.find(std::string("\n") + c + ": oui") == std::string::npos) continue;
                printf("  %s: oui\n", c);

                std::string existing;
                for (const auto & [nm, ex] : Engine::list_memories()) {
                    if (nm == c) { existing = ex; break; }
                }
                // create_memory réinitialise la conversation : on redonne le
                // transcript à chaque extraction
                engine.reset();
                engine.set_grammar("root ::= \"TEXTE: \" [^\\x00]+\n");
                std::string out;
                engine.chat("Conversation passée :\n---\n" + content + "\n---\n"
                            "Extrais en une ou deux phrases factuelles les informations "
                            "durables de catégorie « " + std::string(c) + " » sur "
                            "l'utilisateur (« L'utilisateur s'appelle... / travaille sur... / "
                            "possède... »). "
                            + (existing.empty() ? std::string()
                               : "Souvenir actuel « " + existing + " » : fusionne ses faits "
                                 "encore valides avec les nouveaux. ")
                            + "Format :\nTEXTE: <résumé>",
                            [&](const std::string & p) { out += p; });
                if (out.rfind("TEXTE: ", 0) == 0 && out.size() > 10) {
                    const std::string text = out.substr(7);
                    if (engine.create_memory(c, text)) {
                        printf("  souvenir '%s' : %.120s\n", c, text.c_str());
                        saved = true;
                        n_saved++;
                    }
                }
            }
        } else {
            printf("  (trop court, ignoré)\n");
        }
        (void) saved;
        fs::rename(path, done + "/" + path.filename().string(), ec);
    }

    printf("\ncurate : %zu transcript(s) traité(s), %d souvenir(s) écrit(s)\n",
           pending.size(), n_saved);
    return 0;
}

int main(int argc, char ** argv) {
    engine_params params;
    params.model_path = "../models/deepseek.gguf";
    params.n_predict  = 1024;   // réponses longues ; /continue au-delà
    std::string user_system;
    std::string draft_model;    // mode brouillon (spéculatif) si non vide
    bool transcript = true;
    bool curate     = false;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-m")   && i + 1 < argc) { params.model_path = argv[++i]; }
        else if (!strcmp(argv[i], "-c")   && i + 1 < argc) { params.n_ctx     = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "-ngl") && i + 1 < argc) { params.n_gpu     = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "-n")   && i + 1 < argc) { params.n_predict = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--system") && i + 1 < argc) { user_system = argv[++i]; }
        else if (!strcmp(argv[i], "--kv-q8")) { params.kv_q8 = true; }
        else if (!strcmp(argv[i], "--experts") && i + 1 < argc) { params.n_expert_used = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--no-transcript")) { transcript = false; }
        else if (!strcmp(argv[i], "--curate")) { curate = true; }
        else if (!strcmp(argv[i], "--grammar-file") && i + 1 < argc) {
            FILE * gf = fopen(argv[++i], "rb");
            if (!gf) { fprintf(stderr, "grammar: cannot read %s\n", argv[i]); return 1; }
            char gbuf[16384];
            size_t gn = fread(gbuf, 1, sizeof(gbuf) - 1, gf);
            gbuf[gn] = 0;
            fclose(gf);
            params.grammar = gbuf;
        }
        else if (!strcmp(argv[i], "--cpu-moe")) { params.cpu_moe = true; }
        else if (!strcmp(argv[i], "--moe-gpu") && i + 1 < argc) {
            i++;
            params.n_moe_gpu = !strcmp(argv[i], "auto") ? -1 : atoi(argv[i]);
        }
        else if (!strcmp(argv[i], "--profile-experts")) { params.profile_experts = true; }
        else if (!strcmp(argv[i], "--ssd-tier")) { params.ssd_tier = true; }
        else if (!strcmp(argv[i], "--tier-budget") && i + 1 < argc) { params.tier_budget_mb = atoll(argv[++i]); }
        else if (!strcmp(argv[i], "--draft") && i + 1 < argc) { draft_model = argv[++i]; }
        else if (!strcmp(argv[i], "--vram-reserve") && i + 1 < argc) { params.vram_reserve_mb = atoll(argv[++i]); }
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) { params.seed = (uint32_t) atoll(argv[++i]); }
        else if (!strcmp(argv[i], "--temp") && i + 1 < argc) { params.temp = (float) atof(argv[++i]); }
        else if (!strcmp(argv[i], "--penalty-repeat") && i + 1 < argc) { params.penalty_repeat = (float) atof(argv[++i]); }
        else {
            fprintf(stderr, "usage: %s [-m model.gguf] [--system TEXT] [-c n_ctx] [-ngl n_gpu_layers] [-n n_predict] "
                            "[--no-transcript] [--curate] [--cpu-moe] [--moe-gpu N|auto] "
                            "[--profile-experts] [--ssd-tier] [--tier-budget MB]\n", argv[0]);
            return 1;
        }
    }

    params.system_prompt = user_system;

    // mode brouillon : la cible cède la place réservée (défaut 1,2 Go) au
    // brouillonneur, qui vit tout-GPU avec un contexte court (4k, kv q8 —
    // au-delà, le spéculatif se coupe et le chat continue en mode normal)
    if (!draft_model.empty() && params.vram_reserve_mb == 0) {
        params.vram_reserve_mb = 1200;
    }

    Engine engine;
    if (!engine.load(params)) {
        return 1;   // moteur occupé (instance lock) ou modèle introuvable
    }

    if (!draft_model.empty()) {
        engine_params dp;
        dp.model_path    = draft_model;
        dp.n_ctx         = 4096;
        dp.kv_q8         = true;
        dp.n_gpu         = -1;      // tout-GPU : c'est sa raison d'être
        dp.instance_lock = false;   // plomberie interne, pas un moteur autonome
        if (!engine.load_draft(dp)) {
            return 1;
        }
        printf("brouillonneur : %s (VRAM réservée %llu Mo)\n",
               draft_model.c_str(), (unsigned long long) params.vram_reserve_mb);
    }

    if (curate) {
        return run_curate(engine);
    }

    printf("\n=== chat (Ctrl+C or empty line to quit · /save F · /load F · /memorize N T · /remember N · /memories · /continue) ===\n");

    // journal de conversation, matière première du jardinier (--curate).
    // ouvert au premier vrai tour, une ligne par intervention, flush immédiat
    // (un Ctrl+C ne perd rien)
    FILE * tlog = nullptr;
    const auto log_turn = [&](const char * role, const std::string & text) {
        if (!transcript || text.empty()) return;
        if (!tlog) {
            std::error_code ec;
            std::filesystem::create_directories(transcripts_dir(), ec);
            char path[512];
            const time_t now = time(nullptr);
            struct tm tm_buf;
            localtime_r(&now, &tm_buf);
            snprintf(path, sizeof(path), "%s/%04d%02d%02d-%02d%02d%02d.txt",
                     transcripts_dir().c_str(), tm_buf.tm_year + 1900, tm_buf.tm_mon + 1,
                     tm_buf.tm_mday, tm_buf.tm_hour, tm_buf.tm_min, tm_buf.tm_sec);
            tlog = fopen(path, "a");
        }
        if (tlog) {
            fprintf(tlog, "%s: %s\n", role, text.c_str());
            fflush(tlog);
        }
    };

    char buf_line[4096];
    while (true) {
        printf("\n> ");
        fflush(stdout);
        if (!fgets(buf_line, sizeof(buf_line), stdin)) break;
        std::string line = buf_line;
        while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
        if (line.empty()) break;

        std::string reply;   // réponse du tour, pour le transcript
        const auto print_piece = [&reply](const std::string & piece) {
            reply += piece;
            printf("%s", piece.c_str());
            fflush(stdout);
        };

        const auto print_footer = [&] {
            const auto & st = engine.last_stats();
            printf("\n\033[2m[prefill %.1f tok/s · gen %.1f tok/s · ctx %d/%d]\033[0m\n",
                   st.prefill_speed(), st.gen_speed(), engine.n_past(), engine.n_ctx());
            if (engine.has_draft() && engine.spec_drafted() > 0) {
                printf("\033[2m[brouillon : %.0f%% acceptés (%llu/%llu)]\033[0m\n",
                       100.0 * engine.spec_accepted() / engine.spec_drafted(),
                       (unsigned long long) engine.spec_accepted(),
                       (unsigned long long) engine.spec_drafted());
            }
            if (st.n_gen >= params.n_predict) {
                printf("\033[2m(réponse toujours en cours — /continue pour poursuivre)\033[0m\n");
            }
        };

        // continuation automatique : une réponse arrêtée sur le plafond
        // n_predict (pas sur une vraie fin) est poursuivie d'elle-même,
        // jusqu'à 3 tranches de plus — au-delà, /continue reprend la main
        const auto auto_continue = [&](const Engine::stop_cb & stop) -> bool {
            for (int chunk = 1; chunk < 4 && engine.last_stats().n_gen >= params.n_predict; chunk++) {
                if (stop && stop()) break;
                if (!engine.continue_last(print_piece, stop)) return false;
            }
            return true;
        };

        // reprise manuelle d'une réponse qui a épuisé l'auto-continuation
        if (line == "/continue") {
            if (engine.continue_last(print_piece)) {
                auto_continue(nullptr);
                print_footer();
            } else {
                printf("rien à poursuivre (aucune réponse en cours)\n");
            }
            continue;
        }

        // commandes de session
        if (line.rfind("/save ", 0) == 0) {
            const std::string path = line.substr(6);
            printf(engine.save_session(path) ? "session sauvée -> %s\n" : "échec de sauvegarde (%s)\n", path.c_str());
            continue;
        }
        if (line.rfind("/load ", 0) == 0) {
            const std::string path = line.substr(6);
            if (engine.load_session(path)) {
                printf("session restaurée <- %s (ctx %d/%d)\n", path.c_str(), engine.n_past(), engine.n_ctx());
            } else {
                printf("échec du chargement (%s)\n", path.c_str());
            }
            continue;
        }
        if (line.rfind("/memorize ", 0) == 0) {
            const std::string rest = line.substr(10);
            const size_t sp = rest.find(' ');
            if (sp == std::string::npos) {
                printf("usage : /memorize <nom> <texte>\n");
                continue;
            }
            const std::string name = rest.substr(0, sp), text = rest.substr(sp + 1);
            printf(engine.create_memory(name, text)
                   ? "souvenir '%s' créé (la conversation courante est réinitialisée)\n"
                   : "échec de la création du souvenir '%s'\n", name.c_str());
            continue;
        }
        if (line == "/memories") {
            const auto mems = Engine::list_memories();
            if (mems.empty()) printf("aucun souvenir (%s)\n", Engine::memory_dir().c_str());
            for (const auto & [nm, ex] : mems) {
                printf("- %s%s%s\n", nm.c_str(), ex.empty() ? "" : " : ", ex.c_str());
            }
            continue;
        }
        if (line.rfind("/remember ", 0) == 0) {
            const std::string name = line.substr(10);
            if (engine.recall_memory(name)) {
                printf("souvenir '%s' chargé (ctx %d/%d)\n", name.c_str(), engine.n_past(), engine.n_ctx());
            } else {
                printf("échec du rappel de '%s'\n", name.c_str());
            }
            continue;
        }

        // rappel automatique (phase 11) : au premier message, si des souvenirs
        // existent, le modèle choisit lequel charger — grammaire contrainte sur
        // les noms, « aucun » possible — puis la conversation repart dessus
        if (engine.n_past() == 0) {
            const auto mems = Engine::list_memories();
            if (!mems.empty()) {
                // jugement binaire par souvenir (la seule forme fiable sur ce
                // 16B — le choix d'un nom parmi N conclut « aucun » même quand
                // sa propre REASON dit pertinent) : une ligne « nom: oui|non »
                // par souvenir, dans une seule génération contrainte
                std::string g = "root ::= \"REASON: \" [^\\n\\x00]*", cat;
                for (const auto & [nm, ex] : mems) {
                    g += " \"\\n" + nm + ": \" (\"oui\" | \"non\")";
                    cat += "- " + nm + (ex.empty() ? "" : " : " + ex) + "\n";
                }
                g += "\n";
                std::string out;
                if (engine.set_grammar(g)) {
                    engine.chat("Souvenirs disponibles :\n" + cat +
                        "Premier message de l'utilisateur : « " + line + " »\n"
                        "Raisonne sur une ligne REASON:, puis pour CHAQUE souvenir dis "
                        "s'il contient des informations utiles pour répondre à ce "
                        "message : « nom: oui » ou « nom: non ».",
                        [&](const std::string & p) { out += p; });
                    engine.reset();
                    engine.set_grammar("");
                }
                std::string choice;
                for (const auto & [nm, ex] : mems) {
                    if (out.find("\n" + nm + ": oui") != std::string::npos) { choice = nm; break; }
                }
                if (!choice.empty() && engine.recall_memory(choice)) {
                    printf("\033[2m(souvenir '%s' chargé)\033[0m\n", choice.c_str());
                }
            }
        }

        const bool ok = engine.chat(line, print_piece) && auto_continue(nullptr);
        if (!ok) break;

        log_turn("User", line);
        log_turn("Assistant", reply);
        print_footer();
    }
    if (tlog) fclose(tlog);

    const std::string report = engine.expert_report();
    if (!report.empty()) {
        printf("%s", report.c_str());
    }

    return 0;
}
