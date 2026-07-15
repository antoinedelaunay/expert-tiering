#include "engine.h"

#include "llama.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

static double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// ne laisse passer que les erreurs de la lib
static void log_errors_only(ggml_log_level level, const char * text, void * /*user*/) {
    if (level >= GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

Engine::~Engine() {
    if (batch_) {
        llama_batch_free(*batch_);
        delete batch_;
    }
    if (smpl_)  llama_sampler_free(smpl_);
    if (ctx_)   llama_free(ctx_);
    if (model_) llama_model_free(model_);
    llama_backend_free();

    if (lock_fd_ >= 0) {
        close(lock_fd_); // libère le flock
    }
}

// un seul processus d'inférence à la fois : deux gros modèles sur le même
// GPU/RAM = thrashing garanti (cf. ARCHITECTURE.md §4.5)
bool Engine::acquire_instance_lock() {
    const char * home = getenv("HOME");
    std::string dir = (home ? std::string(home) : ".") + "/.opti";
    mkdir(dir.c_str(), 0755);

    const std::string path = dir + "/instance.lock";
    lock_fd_ = open(path.c_str(), O_CREAT | O_RDWR, 0644);
    if (lock_fd_ < 0) {
        fprintf(stderr, "engine: cannot open %s\n", path.c_str());
        return false;
    }
    if (flock(lock_fd_, LOCK_EX | LOCK_NB) != 0) {
        fprintf(stderr, "engine: une autre instance tourne déjà (lock: %s)\n", path.c_str());
        close(lock_fd_);
        lock_fd_ = -1;
        return false;
    }
    return true;
}

// calibre le nombre de couches MoE dont les experts tiennent en VRAM :
// lit les tailles de tenseurs dans le header gguf (sans charger les données),
// mesure la VRAM libre, et budgète : 92% du libre − poids résidents − marge
// (KV cache + compute buffers).
int Engine::auto_moe_gpu_layers(const std::string & model_path, int n_ctx, bool kv_q8) const {
    gguf_init_params ip = { /*no_alloc =*/ true, /*ctx =*/ nullptr };
    gguf_context * g = gguf_init_from_file(model_path.c_str(), ip);
    if (!g) {
        return 0;
    }

    uint64_t expert_bytes   = 0;
    uint64_t resident_bytes = 0;
    int      n_moe_layers   = 0;

    for (int64_t i = 0; i < gguf_get_n_tensors(g); i++) {
        const char * name = gguf_get_tensor_name(g, i);
        const size_t size = gguf_get_tensor_size(g, i);
        if (strstr(name, "_exps.")) {
            expert_bytes += size;
            if (strstr(name, "ffn_gate_exps")) n_moe_layers++;
        } else {
            resident_bytes += size;
        }
    }
    gguf_free(g);

    if (n_moe_layers == 0 || expert_bytes == 0) {
        return 0;
    }
    const uint64_t stack_bytes = expert_bytes / n_moe_layers;

    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev) {
        return 0;
    }
    size_t free_vram = 0, total_vram = 0;
    ggml_backend_dev_memory(dev, &free_vram, &total_vram);

    // marge : compute buffers + fragmentation, plus le KV cache qui croît
    // avec le contexte (~32 KB/token avec MLA : n_layer × 576 × 2 octets).
    // protection VRAM : 20 % toujours laissés libres (bureau, pics)
    const uint64_t kv_bytes  = (uint64_t) n_ctx * (kv_q8 ? 17 : 32) * 1024;
    const uint64_t reserve   = params_.vram_reserve_mb * 1024ull * 1024ull;
    const uint64_t overhead  = 500ull * 1024 * 1024 + kv_bytes + reserve;
    const uint64_t usable   = (uint64_t)(free_vram * 0.80);
    if (usable < resident_bytes + overhead) {
        return 0;
    }

    int n = (int)((usable - resident_bytes - overhead) / stack_bytes);
    if (n > n_moe_layers) n = n_moe_layers;

    fprintf(stderr,
            "engine: auto moe-gpu : %d/%d couches d'experts en VRAM "
            "(libre %.1f GB, résident %.2f GB, KV %d ctx %.2f GB, %.0f MB/couche)\n",
            n, n_moe_layers, free_vram / 1e9, resident_bytes / 1e9,
            n_ctx, kv_bytes / 1e9, stack_bytes / 1e6);
    return n;
}

bool Engine::load(const engine_params & params) {
    params_ = params;

    if (params_.instance_lock && !acquire_instance_lock()) {
        return false;
    }

    // le tier ne gère que des experts hors VRAM : sans placement explicite,
    // on bascule tous les experts en RAM (le cas d'usage : modèle > RAM)
    if (params_.ssd_tier && !params_.cpu_moe && params_.n_moe_gpu == 0) {
        params_.cpu_moe = true;
    }

    llama_log_set(log_errors_only, nullptr);
    llama_backend_init();

    if (params_.n_moe_gpu < 0) {
        params_.n_moe_gpu = auto_moe_gpu_layers(params_.model_path, params_.n_ctx, params_.kv_q8);
    }

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = params.n_gpu;

    // override du nombre d'experts actifs (générique : la clé dépend de
    // l'archi, on pose les deux familles connues — les clés inconnues du
    // gguf sont ignorées)
    llama_model_kv_override kv_overrides[3] = {};
    if (params.n_expert_used > 0) {
        const char * keys[2] = { "deepseek2.expert_used_count", "glm4moe.expert_used_count" };
        for (int k = 0; k < 2; k++) {
            kv_overrides[k].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
            snprintf(kv_overrides[k].key, sizeof(kv_overrides[k].key), "%s", keys[k]);
            kv_overrides[k].val_i64 = params.n_expert_used;
        }
        mparams.kv_overrides = kv_overrides;
    }

    // placement hybride : les tenseurs d'experts routés (97% du poids)
    // restent en RAM, le reste part en VRAM.
    // avec n_moe_gpu = N, les experts des couches MoE [1..N] restent en VRAM
    // (exécutés full GPU), seules les couches suivantes vont en RAM.
    llama_model_tensor_buft_override cpu_moe_overrides[2] = {
        { nullptr, nullptr },
        { nullptr, nullptr },
    };
    if (params_.cpu_moe || params_.n_moe_gpu > 0) {
        if (params_.n_moe_gpu > 0) {
            cpu_moe_pattern_ = "blk\\.(";
            for (int il = params_.n_moe_gpu + 1; il < 99; il++) {
                if (il > params_.n_moe_gpu + 1) cpu_moe_pattern_ += "|";
                cpu_moe_pattern_ += std::to_string(il);
            }
            cpu_moe_pattern_ += ")\\.ffn_(gate|up|down)_exps\\.";
        } else {
            cpu_moe_pattern_ = "\\.ffn_(gate|up|down)_exps\\.";
        }
        // en mode tier : buffer NORESERVE (l'allocation peut dépasser la RAM,
        // les pages ne se commettent qu'au premier write du pread)
        cpu_moe_overrides[0] = { cpu_moe_pattern_.c_str(),
                                 params_.ssd_tier ? tier_cpu_buffer_type()
                                                  : ggml_backend_cpu_buffer_type() };
        mparams.tensor_buft_overrides = cpu_moe_overrides;
    }

    // tier SSD : les experts streamés (le même motif que l'override CPU) sont
    // alloués sans chargement — leurs pages seront peuplées à la demande.
    // no_host : sans lui, les tenseurs CPU partent en mémoire épinglée
    // (CUDA_Host) — impossible à allouer au-delà de la RAM et impossible à
    // évincer (madvise inopérant sur des pages verrouillées)
    if (params_.ssd_tier && !cpu_moe_pattern_.empty()) {
        mparams.use_mmap         = false;
        mparams.no_host          = true;
        // pas de CPU_REPACK : son layout transformé ne correspond plus aux
        // octets du gguf (le pread du tier serait invalide) et son chargement
        // commet toute la RAM. Les matmuls CPU passent par le chemin générique.
        mparams.use_extra_bufts  = false;
        mparams.tensor_skip_load = cpu_moe_pattern_.c_str();
    }

    model_ = llama_model_load_from_file(params.model_path.c_str(), mparams);
    if (!model_) {
        fprintf(stderr, "engine: unable to load model '%s'\n", params.model_path.c_str());
        return false;
    }

    char arch_name[64] = {0};
    llama_model_meta_val_str(model_, "general.architecture", arch_name, sizeof(arch_name));
    chat_fmt_ = strstr(arch_name, "glm4")           ? chat_fmt::glm4
              : strcmp(arch_name, "llama") == 0     ? chat_fmt::llama3
              : strstr(arch_name, "qwen")           ? chat_fmt::chatml
              : chat_fmt::deepseek;

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = params.n_ctx;

    // protection CPU : jamais plus de 80 % des cœurs (20 % réservés au
    // système) — corrige au passage le défaut hérité de 4 threads fixes
    const int n_thr = std::max(1, ((int) std::thread::hardware_concurrency() * 4) / 5);
    cparams.n_threads       = n_thr;
    cparams.n_threads_batch = n_thr;
    if (params.kv_q8) {
        cparams.type_k = GGML_TYPE_Q8_0;
        cparams.type_v = GGML_TYPE_Q8_0;
    }
    if (params.profile_experts || params_.ssd_tier) {
        // le même callback sert au profiling ET au tier : il observe les
        // choix du router (topk) avant l'exécution des matmuls d'experts
        cparams.cb_eval           = expert_profiler_cb;
        cparams.cb_eval_user_data = this;
    }
    ctx_ = llama_init_from_model(model_, cparams);
    if (!ctx_) {
        fprintf(stderr, "engine: unable to create context\n");
        return false;
    }

    if (params_.ssd_tier && !cpu_moe_pattern_.empty()) {
        const int first = params_.n_moe_gpu > 0 ? params_.n_moe_gpu + 1 : 0;
        if (!tier_.init(model_, params_.model_path, first, llama_model_n_layer(model_),
                        params_.tier_budget_mb * 1024ull * 1024ull)) {
            return false;
        }
    }

    if (!build_sampler()) return false;

    batch_ = new llama_batch(llama_batch_init(params.n_ctx, 0, 1));

    // télémétrie : header écrit une fois ici, puis stores mémoire au fil de
    // l'inférence — le backoffice lit la zone à son rythme. Le brouillonneur
    // interne (sans lock) n'écrit pas : la zone appartient au moteur principal
    if (!params_.instance_lock) {
        return true;
    }
    auto meta_int = [&](const char * suffix, int def) {
        char key[96], val[32];
        snprintf(key, sizeof(key), "%s.%s", arch_name, suffix);
        return llama_model_meta_val_str(model_, key, val, sizeof(val)) > 0 ? atoi(val) : def;
    };
    const int n_layer     = llama_model_n_layer(model_);
    const int n_expert    = meta_int("expert_count", 0);
    const int first_moe   = meta_int("leading_dense_block_count", 0);
    const int expert_used = params_.n_expert_used > 0 ? params_.n_expert_used
                                                      : meta_int("expert_used_count", 0);
    const char * base = strrchr(params_.model_path.c_str(), '/');
    telem_.init(base ? base + 1 : params_.model_path.c_str(), params_.n_ctx,
                n_layer, n_expert > 0 ? n_layer - first_moe : 0, first_moe,
                n_expert, expert_used, params_.n_moe_gpu,
                (params_.profile_experts ? Telemetry::FLAG_PROFILING : 0) |
                (params_.cpu_moe         ? Telemetry::FLAG_CPU_MOE   : 0) |
                (params_.ssd_tier        ? Telemetry::FLAG_TIER      : 0));

    return true;
}

bool Engine::build_sampler() {
    llama_sampler * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    // la grammaire filtre en PREMIER : appliquée après top-k/top-p, elle
    // pourrait se retrouver sans aucun candidat valide (crash upstream connu)
    if (!params_.grammar.empty()) {
        llama_sampler * gs = llama_sampler_init_grammar(llama_model_get_vocab(model_),
                                                        params_.grammar.c_str(), "root");
        if (!gs) {
            fprintf(stderr, "engine: grammaire GBNF invalide\n");
            llama_sampler_free(smpl);
            return false;
        }
        llama_sampler_chain_add(smpl, gs);
    }
    llama_sampler_chain_add(smpl, llama_sampler_init_penalties(params_.penalty_last_n, params_.penalty_repeat, 0.0f, 0.0f));
    llama_sampler_chain_add(smpl, llama_sampler_init_top_k(params_.top_k));
    llama_sampler_chain_add(smpl, llama_sampler_init_top_p(params_.top_p, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_min_p(params_.min_p, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(params_.temp));
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(params_.seed));

    if (smpl_) llama_sampler_free(smpl_);
    smpl_ = smpl;
    return true;
}

bool Engine::set_grammar(const std::string & grammar) {
    const std::string prev = params_.grammar;
    params_.grammar = grammar;
    if (!build_sampler()) {   // GBNF invalide : on restaure l'ancienne
        params_.grammar = prev;
        return false;
    }
    return true;
}

int Engine::n_ctx() const {
    return params_.n_ctx;
}

// décode des ids de tokens à la position courante (prefill ou rejeu)
bool Engine::decode_tokens(const int32_t * tokens, int n_tokens) {
    if (n_past_ + n_tokens >= params_.n_ctx) {
        fprintf(stderr, "engine: context full (%d + %d >= %d)\n", n_past_, n_tokens, params_.n_ctx);
        return false;
    }

    batch_->n_tokens = n_tokens;
    for (int i = 0; i < n_tokens; i++) {
        batch_->token[i]     = tokens[i];
        batch_->pos[i]       = n_past_ + i;
        batch_->n_seq_id[i]  = 1;
        batch_->seq_id[i][0] = 0;
        batch_->logits[i]    = (i == n_tokens - 1);
    }
    if (llama_decode(ctx_, *batch_)) {
        fprintf(stderr, "engine: llama_decode failed (prefill)\n");
        return false;
    }
    n_past_ += n_tokens;
    token_history_.insert(token_history_.end(), tokens, tokens + n_tokens);

    return true;
}

// tokenize + prefill un texte à la position courante
bool Engine::decode_prompt(const std::string & text) {
    const llama_vocab * vocab = llama_model_get_vocab(model_);

    std::vector<llama_token> tokens(text.size() + 8);
    int n_tokens = llama_tokenize(vocab, text.c_str(), text.size(),
                                  tokens.data(), tokens.size(), n_past_ == 0, /*parse_special*/ true);
    if (n_tokens < 0) {
        fprintf(stderr, "engine: tokenization failed\n");
        return false;
    }
    tokens.resize(n_tokens);

    if (!decode_tokens(tokens.data(), n_tokens)) {
        return false;
    }

    // miroir du brouillonneur : mêmes ids (même tokenizer), même position.
    // s'il déborde (son contexte est plus court), le spéculatif se coupera
    if (draft_ && !draft_->decode_tokens(tokens.data(), n_tokens)) {
        fprintf(stderr, "engine: brouillonneur désynchronisé (contexte plein ?)\n");
    }

    return true;
}

bool Engine::chat(const std::string & user_msg, const token_cb & on_piece,
                  const stop_cb & should_stop) {
    if (!loaded()) {
        return false;
    }

    stats_ = {};
    spec_drafted_ = spec_accepted_ = 0;

    std::string prompt;
    if (chat_fmt_ == chat_fmt::glm4) {
        // format GLM-4 : [gMASK]<sop><|system|>\n...<|user|>\n...<|assistant|>\n
        if (n_past_ == 0) {
            prompt = "[gMASK]<sop>";
            if (!params_.system_prompt.empty()) {
                prompt += "<|system|>\n" + params_.system_prompt;
            }
        }
        prompt += "<|user|>\n" + user_msg + "<|assistant|>\n";
    } else if (chat_fmt_ == chat_fmt::chatml) {
        // format ChatML (Qwen) : <|im_start|>role\n...<|im_end|>
        if (n_past_ == 0 && !params_.system_prompt.empty()) {
            prompt = "<|im_start|>system\n" + params_.system_prompt + "<|im_end|>\n";
        }
        prompt += "<|im_start|>user\n" + user_msg + "<|im_end|>\n<|im_start|>assistant\n";
    } else if (chat_fmt_ == chat_fmt::llama3) {
        // format Llama-3 : headers <|start_header_id|>role<|end_header_id|>,
        // tours clos par <|eot_id|> (EOG). Le BOS <|begin_of_text|> vient du
        // tokenizer (add_bos) au premier decode, pas du texte.
        if (n_past_ == 0 && !params_.system_prompt.empty()) {
            prompt = "<|start_header_id|>system<|end_header_id|>\n\n"
                   + params_.system_prompt + "<|eot_id|>";
        }
        prompt += "<|start_header_id|>user<|end_header_id|>\n\n" + user_msg
                + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n";
    } else {
        // format DeepSeek : [system \n\n] User: ... \n\nAssistant:
        if (n_past_ == 0 && !params_.system_prompt.empty()) {
            prompt = params_.system_prompt + "\n\n";
        }
        prompt += (n_past_ == 0 ? "User: " : "\nUser: ") + user_msg + "\n\nAssistant:";
    }
    const int n_before = n_past_;
    double t0 = now_s();
    telem_.begin_prefill();
    if (!decode_prompt(prompt)) {
        return false;
    }
    stats_.t_prefill = now_s() - t0;
    stats_.n_prompt  = n_past_ - n_before;
    telem_.end_prefill(stats_.n_prompt, (uint64_t)(stats_.t_prefill * 1e6), n_past_);

    // la grammaire (et les pénalités) repartent de zéro à chaque réponse
    llama_sampler_reset(smpl_);

    return gen_loop(on_piece, should_stop);
}

bool Engine::gen_loop(const token_cb & on_piece, const stop_cb & should_stop) {
    const llama_vocab * vocab = llama_model_get_vocab(model_);

    constexpr int SPEC_K = 6;   // longueur de brouillon (cf. plan mode brouillon)

    const double t0 = now_s();
    for (int i = 0; i < params_.n_predict && n_past_ < params_.n_ctx - 1; i++) {
        if (should_stop && should_stop()) break;   // interruption demandée

        // mode brouillon : cycle spéculatif quand les conditions le
        // permettent (brouillonneur synchrone, pas de grammaire, budget)
        if (spec_ready(SPEC_K) && i + SPEC_K + 1 < params_.n_predict) {
            bool done = false;
            int  ne = 0, na = 0;
            if (!spec_cycle(SPEC_K, on_piece, &done, &ne, &na)) {
                return false;
            }
            i += ne > 0 ? ne - 1 : 0;   // le for ajoute déjà son 1
            if (done) break;
            continue;
        }

        llama_token tok = llama_sampler_sample(smpl_, ctx_, -1);
        if (llama_vocab_is_eog(vocab, tok)) {
            break;
        }

        char buf[256];
        int n_chars = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, true);
        if (n_chars > 0 && on_piece) {
            on_piece(std::string(buf, n_chars));
        }

        batch_->n_tokens     = 1;
        batch_->token[0]     = tok;
        batch_->pos[0]       = n_past_;
        batch_->n_seq_id[0]  = 1;
        batch_->seq_id[0][0] = 0;
        batch_->logits[0]    = true;
        if (llama_decode(ctx_, *batch_)) {
            fprintf(stderr, "engine: llama_decode failed (gen)\n");
            return false;
        }
        n_past_++;
        stats_.n_gen++;
        token_history_.push_back(tok);
        telem_.on_gen_token(n_past_);
        if (draft_) {
            draft_->decode_tokens(&tok, 1);   // miroir (tours à grammaire compris)
        }
        if (tier_.active()) {
            if (++tier_decay_countdown_ >= 256) {   // vieillissement LFU
                tier_decay_countdown_ = 0;
                tier_.decay_hotness();
            }
            telem_.set_tier(tier_.hits(), tier_.misses(), tier_.bytes_read(),
                            tier_.resident_bytes(), tier_.budget_bytes());
        }
    }
    stats_.t_gen = now_s() - t0;
    telem_.end_gen(stats_.n_gen, (uint64_t)(stats_.t_gen * 1e6));

    return true;
}

bool Engine::spec_ready(int k) const {
    return draft_ != nullptr &&
           params_.grammar.empty() &&                 // grammaire = mode normal
           draft_->n_past_ == n_past_ &&              // miroirs synchrones
           draft_->n_past_ + k + 1 < draft_->params_.n_ctx &&
           n_past_ + k + 1 < params_.n_ctx;
}

// un cycle spéculatif. Invariant d'entrée/sortie : les logits de la cible
// et du brouillonneur sont disponibles pour la position courante, les deux
// KV alignés sur les tokens émis. Les tokens émis sortent TOUJOURS du
// sampler de la cible (pénalités comprises) : distribution exacte, le
// brouillon ne fait qu'accélérer.
bool Engine::spec_cycle(int k, const token_cb & on_piece, bool * done,
                        int * n_emitted, int * n_accepted) {
    const llama_vocab * vocab   = llama_model_get_vocab(model_);
    const int           n_vocab = llama_vocab_n_tokens(vocab);
    const int           base    = n_past_;

    *done = false;
    *n_emitted = *n_accepted = 0;

    const auto emit = [&](llama_token t) {
        char buf[256];
        const int n = llama_token_to_piece(vocab, t, buf, sizeof(buf), 0, true);
        if (n > 0 && on_piece) on_piece(std::string(buf, n));
        token_history_.push_back(t);
        stats_.n_gen++;
        (*n_emitted)++;
        telem_.on_gen_token(base + *n_emitted);
    };

    // t0 : le prochain token selon la cible — samplé AVANT que le lot de
    // vérification n'écrase les logits courants
    const llama_token t0 = llama_sampler_sample(smpl_, ctx_, -1);

    // 1. brouillon : jusqu'à k tokens argmax (le brouillonneur avance son KV)
    std::vector<int32_t> d;
    d.reserve(k);
    for (int j = 0; j < k; j++) {
        const float * lg = llama_get_logits_ith(draft_->ctx_, -1);
        int best = 0;
        for (int t = 1; t < n_vocab; t++) {
            if (lg[t] > lg[best]) best = t;
        }
        if (!draft_->decode_tokens(&best, 1)) break;
        d.push_back(best);
        if (llama_vocab_is_eog(vocab, best)) break;
    }
    spec_drafted_ += d.size();

    // resynchronise le brouillonneur sur les E tokens réellement émis :
    // rollback à base puis rejeu (E ≤ k+1 tokens sur un 0.6B ≈ négligeable)
    const auto draft_resync = [&](const std::vector<int32_t> & emitted) {
        llama_memory_seq_rm(llama_get_memory(draft_->ctx_), 0, base, -1);
        draft_->n_past_ = base;
        draft_->token_history_.resize((size_t) base);
        if (!emitted.empty()) {
            draft_->decode_tokens(emitted.data(), (int) emitted.size());
        }
    };

    std::vector<int32_t> emitted;

    if (llama_vocab_is_eog(vocab, t0)) {
        // fin de génération avant tout : rien à émettre, brouillon jeté
        *done = true;
        draft_resync(emitted);   // vide → simple rollback du brouillonneur
        return true;
    }

    if (d.empty() || t0 != d[0]) {
        // désaccord immédiat (ou brouillon vide) : la cible impose t0,
        // aucun lot de vérification nécessaire
        emit(t0);
        emitted.push_back(t0);
        if (!decode_tokens_target_only(&t0, 1)) return false;
        draft_resync(emitted);
        return true;
    }

    // t0 == d[0] : vérification du lot entier en UNE passe cible
    emit(t0);
    emitted.push_back(t0);
    (*n_accepted)++;
    spec_accepted_++;

    batch_->n_tokens = (int) d.size();
    for (size_t i = 0; i < d.size(); i++) {
        batch_->token[i]     = d[i];
        batch_->pos[i]       = base + (int) i;
        batch_->n_seq_id[i]  = 1;
        batch_->seq_id[i][0] = 0;
        batch_->logits[i]    = true;
    }
    if (llama_decode(ctx_, *batch_)) {
        fprintf(stderr, "engine: llama_decode failed (spec verify)\n");
        return false;
    }
    n_past_ = base + (int) d.size();   // provisoire, ajusté ci-dessous

    // positions suivantes : t_j samplé sur logits[j-1] du lot
    size_t j = 1;
    for (; j < d.size(); j++) {
        const llama_token tj = llama_sampler_sample(smpl_, ctx_, (int) j - 1);
        if (tj != d[j] || llama_vocab_is_eog(vocab, tj)) {
            // désaccord ou fin : on jette d[j..] ; tj n'est émis que s'il
            // n'est pas un token de fin (parité avec le mode normal)
            llama_memory_seq_rm(llama_get_memory(ctx_), 0, base + (int) j, -1);
            n_past_ = base + (int) j;
            if (llama_vocab_is_eog(vocab, tj)) {
                *done = true;
            } else {
                emit(tj);
                emitted.push_back(tj);
                if (!decode_tokens_target_only(&tj, 1)) return false;
            }
            draft_resync(emitted);
            return true;
        }
        emit(tj);
        emitted.push_back(tj);
        (*n_accepted)++;
        spec_accepted_++;
    }

    // lot entièrement accepté : token bonus depuis les derniers logits
    const llama_token tb = llama_sampler_sample(smpl_, ctx_, (int) d.size() - 1);
    if (llama_vocab_is_eog(vocab, tb)) {
        *done = true;
    } else {
        emit(tb);
        emitted.push_back(tb);
        if (!decode_tokens_target_only(&tb, 1)) return false;
    }
    draft_resync(emitted);
    return true;
}

// décode sur la cible uniquement (sans miroir brouillonneur ni historique —
// le cycle spéculatif tient sa propre comptabilité d'émission)
bool Engine::decode_tokens_target_only(const int32_t * tokens, int n_tokens) {
    if (n_past_ + n_tokens >= params_.n_ctx) return false;
    batch_->n_tokens = n_tokens;
    for (int i = 0; i < n_tokens; i++) {
        batch_->token[i]     = tokens[i];
        batch_->pos[i]       = n_past_ + i;
        batch_->n_seq_id[i]  = 1;
        batch_->seq_id[i][0] = 0;
        batch_->logits[i]    = (i == n_tokens - 1);
    }
    if (llama_decode(ctx_, *batch_)) {
        return false;
    }
    n_past_ += n_tokens;
    return true;
}

bool Engine::load_draft(const engine_params & draft_params) {
    draft_ = std::make_unique<Engine>();
    if (!draft_->load(draft_params)) {
        fprintf(stderr, "engine: échec du chargement du brouillonneur\n");
        draft_.reset();
        return false;
    }
    return true;
}

bool Engine::continue_last(const token_cb & on_piece, const stop_cb & should_stop) {
    if (!loaded() || n_past_ == 0) {
        return false;
    }
    // pas de reset du sampler : pénalités et état de grammaire continuent
    stats_ = {};
    telem_.set_generating();
    return gen_loop(on_piece, should_stop);
}

bool Engine::save_session(const std::string & path) {
    if (!loaded()) return false;

    if (!llama_state_save_file(ctx_, path.c_str(),
                               token_history_.data(), token_history_.size())) {
        fprintf(stderr, "engine: échec de la sauvegarde de session '%s'\n", path.c_str());
        return false;
    }
    return true;
}

bool Engine::load_session(const std::string & path) {
    if (!loaded()) return false;

    std::vector<int32_t> tokens(params_.n_ctx);
    size_t n_tokens = 0;
    if (!llama_state_load_file(ctx_, path.c_str(),
                               tokens.data(), tokens.size(), &n_tokens)) {
        fprintf(stderr, "engine: échec du chargement de session '%s'\n", path.c_str());
        return false;
    }
    tokens.resize(n_tokens);
    token_history_ = std::move(tokens);
    n_past_ = (int) n_tokens;
    telem_.set_n_past(n_past_);
    if (smpl_) {
        llama_sampler_reset(smpl_);
    }
    return true;
}

std::string Engine::memory_dir() {
    const char * home = getenv("HOME");
    return (home ? std::string(home) : ".") + "/.opti/memories";
}

bool Engine::create_memory(const std::string & name, const std::string & text) {
    if (!loaded() || name.empty() || text.empty()) return false;

    mkdir(memory_dir().c_str(), 0755);

    // contexte autoporteur : system prompt courant + le souvenir énoncé
    reset();
    std::string block;
    if (!params_.system_prompt.empty()) {
        block = params_.system_prompt + "\n\n";
    }
    block += "Contexte mémorisé : " + text + "\n";
    if (!decode_prompt(block)) {
        reset();
        return false;
    }

    const bool ok = save_session(memory_dir() + "/" + name + ".kv");
    if (ok) {   // texte gardé en clair pour le rappel automatique (list_memories)
        FILE * tf = fopen((memory_dir() + "/" + name + ".txt").c_str(), "wb");
        if (tf) {
            fwrite(text.data(), 1, text.size(), tf);
            fclose(tf);
        }
    }
    reset();
    return ok;
}

std::vector<std::pair<std::string, std::string>> Engine::list_memories() {
    static const char * safe =
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-";
    std::vector<std::pair<std::string, std::string>> out;
    std::error_code ec;
    for (const auto & e : std::filesystem::directory_iterator(memory_dir(), ec)) {
        if (e.path().extension() != ".kv") continue;
        const std::string name = e.path().stem().string();
        if (name.empty() || name.find_first_not_of(safe) != std::string::npos) continue;

        std::string excerpt;
        FILE * f = fopen((memory_dir() + "/" + name + ".txt").c_str(), "rb");
        if (f) {
            char buf[120];
            excerpt.assign(buf, fread(buf, 1, sizeof(buf), f));
            fclose(f);
            for (auto & c : excerpt) if (c == '\n') c = ' ';
        }
        out.emplace_back(name, excerpt);
    }
    std::sort(out.begin(), out.end());
    return out;
}

bool Engine::recall_memory(const std::string & name) {
    if (!loaded() || name.empty()) return false;
    if (n_past_ > 0) {
        fprintf(stderr, "engine: /remember uniquement en début de conversation\n");
        return false;
    }
    return load_session(memory_dir() + "/" + name + ".kv");
}

std::string Engine::format_prompt(const std::vector<std::pair<std::string, std::string>> & messages) const {
    std::string prompt;
    if (chat_fmt_ == chat_fmt::glm4) {
        prompt = "[gMASK]<sop>";
        for (const auto & [role, content] : messages) {
            prompt += "<|" + role + "|>\n" + content;
        }
        prompt += "<|assistant|>\n";
    } else if (chat_fmt_ == chat_fmt::llama3) {
        for (const auto & [role, content] : messages) {
            prompt += "<|start_header_id|>" + role + "<|end_header_id|>\n\n"
                    + content + "<|eot_id|>";
        }
        prompt += "<|start_header_id|>assistant<|end_header_id|>\n\n";
    } else if (chat_fmt_ == chat_fmt::chatml) {
        for (const auto & [role, content] : messages) {
            prompt += "<|im_start|>" + role + "\n" + content + "<|im_end|>\n";
        }
        prompt += "<|im_start|>assistant\n";
    } else {
        for (const auto & [role, content] : messages) {
            if (role == "system")         prompt += content + "\n\n";
            else if (role == "user")      prompt += "User: " + content + "\n\n";
            else if (role == "assistant") prompt += "Assistant: " + content + "<｜end▁of▁sentence｜>";
        }
        prompt += "Assistant:";
    }
    return prompt;
}

bool Engine::generate(const std::string & prompt, const token_cb & on_piece,
                      const stop_cb & should_stop) {
    if (!loaded()) return false;

    reset();
    stats_ = {};
    spec_drafted_ = spec_accepted_ = 0;

    double t0 = now_s();
    telem_.begin_prefill();
    if (!decode_prompt(prompt)) {
        return false;
    }
    stats_.t_prefill = now_s() - t0;
    stats_.n_prompt  = n_past_;
    telem_.end_prefill(stats_.n_prompt, (uint64_t)(stats_.t_prefill * 1e6), n_past_);

    return gen_loop(on_piece, should_stop);
}

void Engine::reset() {
    if (ctx_) {
        llama_memory_clear(llama_get_memory(ctx_), true);
    }
    if (smpl_) {
        llama_sampler_reset(smpl_);
    }
    n_past_ = 0;
    token_history_.clear();
    telem_.set_n_past(0);
    if (draft_) {
        draft_->reset();   // le miroir repart avec la conversation
    }
}

// callback d'observation du graphe : capture les tenseurs "ffn_moe_topk-<il>"
// (choix du router, I32 [n_expert_used, n_tokens]) et compte les activations
bool Engine::expert_profiler_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    static const char * prefix = "ffn_moe_topk-";
    if (ask) {
        return strncmp(t->name, prefix, strlen(prefix)) == 0;
    }

    auto * self = static_cast<Engine *>(user_data);
    const int il = atoi(t->name + strlen(prefix));

    const int64_t n_used   = t->ne[0];
    const int64_t n_tokens = t->ne[1];

    std::vector<int32_t> ids(n_used * n_tokens);
    ggml_backend_tensor_get(t, ids.data(), 0, ids.size() * sizeof(int32_t));

    // tier SSD : rendre résidentes les tranches choisies — le scheduler a
    // coupé l'exécution à ce nœud, le matmul des experts n'a pas encore lu
    if (self->tier_.active()) {
        self->tier_.ensure_resident(il, ids.data(), (int) ids.size());
    }

    if ((size_t) il >= self->expert_counts_.size()) {
        self->expert_counts_.resize(il + 1);
        self->expert_seq_.resize(il + 1);
    }
    auto & counts = self->expert_counts_[il];
    auto & seq    = self->expert_seq_[il];
    for (int32_t id : ids) {
        if (id < 0) continue;
        if ((size_t) id >= counts.size()) counts.resize(id + 1, 0);
        counts[id]++;
        seq.push_back((uint16_t) id);
        self->telem_.count_expert(il, id);
    }

    return true; // continuer l'exécution du graphe
}

std::string Engine::expert_report() const {
    if (expert_counts_.empty()) {
        return "";
    }

    std::string out;
    char buf[256];

    // taille d'un expert bf16 deepseek2-lite : 3 matrices n_embd x n_ff_exp
    const double expert_mb = 3.0 * 2048 * 1408 * 2 / 1e6; // ~17.3 MB

    uint64_t total_all = 0;
    int n_moe_layers = 0;
    size_t n_expert = 0;

    out += "\n=== profiling des experts MoE ===\n";
    out += "couche | total | top-8 les plus utilisés (part)\n";

    for (size_t il = 0; il < expert_counts_.size(); il++) {
        const auto & counts = expert_counts_[il];
        if (counts.empty()) continue;
        n_moe_layers++;
        n_expert = std::max(n_expert, counts.size());

        uint64_t total = 0;
        for (uint64_t c : counts) total += c;
        total_all += total;

        std::vector<size_t> idx(counts.size());
        for (size_t i = 0; i < idx.size(); i++) idx[i] = i;
        std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return counts[a] > counts[b]; });

        uint64_t top8 = 0;
        for (size_t i = 0; i < 8 && i < idx.size(); i++) top8 += counts[idx[i]];

        snprintf(buf, sizeof(buf), "%6zu | %5llu | ", il, (unsigned long long) total);
        out += buf;
        for (size_t i = 0; i < 4 && i < idx.size(); i++) {
            snprintf(buf, sizeof(buf), "e%zu:%.0f%% ", idx[i], 100.0 * counts[idx[i]] / total);
            out += buf;
        }
        snprintf(buf, sizeof(buf), "| top8 = %.0f%%\n", 100.0 * top8 / total);
        out += buf;
    }

    out += "\n--- hit-rate simulé, cache LRU de N experts par couche ---\n";
    for (int n : {8, 16, 24, 32}) {
        uint64_t hits = 0, total = 0;
        for (const auto & seq : expert_seq_) {
            if (seq.empty()) continue;
            std::vector<uint16_t> lru; // front = plus récent
            for (uint16_t id : seq) {
                total++;
                auto it = std::find(lru.begin(), lru.end(), id);
                if (it != lru.end()) {
                    hits++;
                    lru.erase(it);
                } else if ((int) lru.size() >= n) {
                    lru.pop_back();
                }
                lru.insert(lru.begin(), id);
            }
        }
        const double vram_gb = n * n_moe_layers * expert_mb / 1e3;
        snprintf(buf, sizeof(buf), "LRU-%-2d /%zu par couche : %5.1f%% hits · ~%.1f GB VRAM\n",
                 n, n_expert, total ? 100.0 * hits / total : 0.0, vram_gb);
        out += buf;
    }

    out += "\n--- hit-rate simulé d'un cache statique top-N par couche ---\n";
    for (int n : {8, 16, 24, 32, 48}) {
        uint64_t hits = 0;
        for (const auto & counts : expert_counts_) {
            if (counts.empty()) continue;
            std::vector<uint64_t> sorted(counts.begin(), counts.end());
            std::sort(sorted.rbegin(), sorted.rend());
            for (int i = 0; i < n && (size_t) i < sorted.size(); i++) hits += sorted[i];
        }
        const double vram_gb = n * n_moe_layers * expert_mb / 1e3;
        snprintf(buf, sizeof(buf), "top-%-2d /%zu par couche : %5.1f%% hits · ~%.1f GB VRAM\n",
                 n, n_expert, 100.0 * hits / total_all, vram_gb);
        out += buf;
    }

    return out;
}
