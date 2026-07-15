// engine.h — API unique du moteur d'inférence Opti
//
// Toutes les façades (cli, server, agent, bench) passent par cette API.
// C'est ici que viendront se greffer : streaming d'experts, memory system,
// KV compression, instance lock (cf. ARCHITECTURE.md).

#pragma once

#include "telemetry.h"
#include "tier.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

struct engine_params {
    std::string model_path;

    // consigne de cadrage injectée en tête de conversation (template
    // DeepSeek : le system précède le premier tour). vide = aucun.
    std::string system_prompt;

    int n_ctx     = 16384;  // taille du contexte (le modèle supporte 160k via YaRN)
    int n_gpu     = -1;     // couches sur GPU (-1 = toutes)
    int n_predict = 512;    // tokens max par réponse

    // placement hybride (étape 1 du streaming) : experts routés en RAM,
    // tout le reste (attention, router, shared experts) en VRAM
    bool cpu_moe = false;

    // placement fin par couche : les experts des n_moe_gpu premières couches
    // MoE restent en VRAM (exécutés full GPU), les autres suivent cpu_moe.
    // -1 = auto : calibre N sur la VRAM libre (header gguf + mémoire device).
    int n_moe_gpu = 0;

    // grammaire GBNF contraignant chaque réponse (vide = libre).
    // le modèle ne PEUT pas produire une sortie hors grammaire — clé pour
    // les appels d'outils fiables sur les petits modèles.
    std::string grammar;

    // nombre d'experts actifs par token (0 = valeur du modèle).
    // en réduire = moins d'octets lus par token (plus rapide), un peu
    // moins de qualité — mesurer la PPL avant d'adopter.
    int n_expert_used = 0;

    // KV cache quantizé en q8_0 : ~2x moins de VRAM par token de contexte,
    // perte de qualité négligeable
    bool kv_q8 = false;

    // profiling du routing MoE (étape 2) : compte les choix du router
    // par couche ; rapport via expert_report()
    bool profile_experts = false;

    // tier SSD→RAM explicite (étape 6) : les experts streamés ne sont PAS
    // chargés au démarrage ; le router déclenche des lectures dirigées par
    // tranche d'expert, sous budget RAM avec éviction LFU-décroissante.
    // Pour les modèles plus gros que la RAM (remplace le paging aveugle).
    bool     ssd_tier       = false;
    uint64_t tier_budget_mb = 0;   // 0 = auto (90 % de MemAvailable)

    // VRAM réservée (Mo), déduite AVANT la calibration --moe-gpu auto —
    // garantit la place du brouillonneur spéculatif (répartition : le
    // brouillonneur en VRAM, la cible cède ~3 couches d'experts à la RAM)
    uint64_t vram_reserve_mb = 0;

    // instance lock : porté par le moteur principal uniquement ; le
    // brouillonneur interne du mode spéculatif en est exempté
    bool instance_lock = true;

    // sampling
    float    temp           = 0.30f;
    float    top_p          = 0.95f;
    int      top_k          = 40;
    float    min_p          = 0.05f;
    float    penalty_repeat = 1.10f;
    int      penalty_last_n = 64;
    uint32_t seed           = 0xFFFFFFFF; // LLAMA_DEFAULT_SEED
};

class Engine {
public:
    Engine() = default;
    ~Engine();

    Engine(const Engine &) = delete;
    Engine & operator=(const Engine &) = delete;

    // charge le modèle et prépare le contexte ; false + message sur stderr si échec
    bool load(const engine_params & params);

    // envoie un message utilisateur, stream la réponse morceau par morceau.
    // retourne false si le decode échoue ou si le contexte est plein.
    // should_stop (optionnel) : consulté avant chaque token ; s'il renvoie
    // true, la génération s'arrête proprement (état KV cohérent) — permet à une
    // façade d'interrompre la réflexion sur une touche.
    using token_cb = std::function<void(const std::string & piece)>;
    using stop_cb  = std::function<bool()>;
    bool chat(const std::string & user_msg, const token_cb & on_piece,
              const stop_cb & should_stop = nullptr);

    // génération sur prompt brut : réinitialise la conversation, prefill le
    // texte tel quel (sans formatage chat) et génère jusqu'à EOG/n_predict.
    // pour les façades qui gèrent leur propre template (server).
    bool generate(const std::string & prompt, const token_cb & on_piece,
                  const stop_cb & should_stop = nullptr);

    // poursuit la réponse précédente là où elle s'est arrêtée (plafond
    // n_predict atteint) : aucun nouveau tour, le sampling reprend à la
    // position courante — état de grammaire et pénalités conservés.
    bool continue_last(const token_cb & on_piece, const stop_cb & should_stop = nullptr);

    // mode brouillon (spéculatif) : charge un second moteur léger qui
    // proposera des tokens que la cible vérifiera par lots. Le brouillonneur
    // est de la plomberie : pas d'outils/souvenirs/lock, KV maintenu en
    // miroir de la conversation (mêmes ids de tokens — même tokenizer requis).
    bool load_draft(const engine_params & draft_params);
    bool has_draft() const { return draft_ != nullptr; }
    // stats du mode brouillon sur la dernière réponse
    uint64_t spec_drafted()  const { return spec_drafted_; }
    uint64_t spec_accepted() const { return spec_accepted_; }

    // oublie la conversation en cours (garde le modèle chargé)
    void reset();

    // remplace la grammaire contraignante à chaud (reconstruit le sampler).
    // permet à une façade agent d'ajuster la contrainte entre deux tours
    // (ex : interdire ANSWER tant qu'aucun outil n'a tourné). "" = libre.
    // false si la GBNF est invalide (l'ancien sampler est conservé).
    bool set_grammar(const std::string & grammar);

    // persistance de session : sauvegarde/restaure l'état complet de la
    // conversation (KV cache + historique de tokens) — reprise instantanée
    // sans re-prefill.
    bool save_session(const std::string & path);
    bool load_session(const std::string & path);

    // souvenirs nommés : segments KV précalculés, indépendants des sessions,
    // stockés dans ~/.opti/memories/<nom>.kv.
    // create_memory : fige un texte (précédé du system prompt courant) en
    // souvenir rechargeable. écrase la conversation courante.
    // recall_memory : charge un souvenir comme contexte de départ —
    // uniquement en début de conversation (n_past == 0).
    bool create_memory(const std::string & name, const std::string & text);
    bool recall_memory(const std::string & name);
    static std::string memory_dir();

    // souvenirs disponibles : {nom, extrait du texte mémorisé} — pour le
    // rappel automatique (la façade fait choisir le nom au modèle via une
    // grammaire contrainte). Noms filtrés sûrs pour une GBNF.
    static std::vector<std::pair<std::string, std::string>> list_memories();

    // stats de la dernière réponse (remplies par chat())
    struct stats {
        int    n_prompt  = 0;  // tokens du prompt (prefill)
        int    n_gen     = 0;  // tokens générés
        double t_prefill = 0;  // secondes
        double t_gen     = 0;  // secondes
        double prefill_speed() const { return t_prefill > 0 ? n_prompt / t_prefill : 0; }
        double gen_speed()     const { return t_gen     > 0 ? n_gen    / t_gen     : 0; }
    };
    const stats & last_stats() const { return stats_; }

    // format de chat détecté depuis l'architecture du modèle
    enum class chat_fmt { deepseek, glm4, llama3, chatml };
    chat_fmt format() const { return chat_fmt_; }

    // construit le prompt complet depuis un historique {role, content}
    // (system/user/assistant) avec l'amorce assistant finale — pour les
    // façades qui rejouent l'historique (server)
    std::string format_prompt(const std::vector<std::pair<std::string, std::string>> & messages) const;

    // rapport de profiling MoE (vide si profile_experts est off ou rien capturé) :
    // distribution d'usage + hit-rate simulé d'un cache top-N par couche
    std::string expert_report() const;

    // état
    bool loaded()    const { return ctx_ != nullptr; }
    int  n_ctx()     const;
    int  n_past()    const { return n_past_; }

private:
    struct llama_model *   model_ = nullptr;
    struct llama_context * ctx_   = nullptr;
    struct llama_sampler * smpl_  = nullptr;
    struct llama_batch *   batch_ = nullptr;

    engine_params params_;
    int n_past_ = 0;
    stats stats_;

    // historique des tokens de la conversation (sauvé avec la session)
    std::vector<int32_t> token_history_;

    chat_fmt chat_fmt_ = chat_fmt::deepseek;

    // profiling MoE : compteurs d'activation [couche][expert]
    // + séquence d'accès par couche (pour simuler un cache LRU)
    std::vector<std::vector<uint64_t>> expert_counts_;
    std::vector<std::vector<uint16_t>> expert_seq_;
    static bool expert_profiler_cb(struct ggml_tensor * t, bool ask, void * user_data);

    // pattern d'override construit dynamiquement (doit survivre au load)
    std::string cpu_moe_pattern_;

    // télémétrie passive pour le backoffice (mmap /dev/shm, cf. telemetry.h)
    Telemetry telem_;

    // tier SSD→RAM des experts streamés (cf. tier.h) ; inactif par défaut
    Tier tier_;
    int  tier_decay_countdown_ = 0;

    // brouillonneur du mode spéculatif (nullptr = mode normal)
    std::unique_ptr<Engine> draft_;

    // décode des ids de tokens à la position courante (cœur de decode_prompt,
    // et miroir du KV brouillonneur — même tokenizer ⇒ mêmes ids)
    bool decode_tokens(const int32_t * tokens, int n_tokens);

    // ── mode brouillon (cycle spéculatif) ─────────────────────────────────
    // conditions d'activation du spéculatif pour le prochain cycle
    bool spec_ready(int k) const;
    // un cycle : le brouillonneur propose ≤ k tokens, la cible les vérifie
    // en une passe, les tokens émis sortent TOUJOURS du sampler de la cible
    // (distribution exacte). retourne false sur erreur de decode ; *done =
    // true si EOG émis. n_emitted/n_accepted pour les stats.
    bool spec_cycle(int k, const token_cb & on_piece, bool * done,
                    int * n_emitted, int * n_accepted);
    // décode sur la cible uniquement (le cycle spéculatif tient sa propre
    // comptabilité d'émission)
    bool decode_tokens_target_only(const int32_t * tokens, int n_tokens);
    // stats spéculatives (cumulées sur la réponse en cours)
    uint64_t spec_drafted_  = 0;   // tokens proposés par le brouillonneur
    uint64_t spec_accepted_ = 0;   // tokens acceptés tels quels

    // instance lock : un seul moteur à la fois sur la machine
    int lock_fd_ = -1;
    bool acquire_instance_lock();

    // calibration auto de n_moe_gpu (tient compte du KV cache pour n_ctx)
    int auto_moe_gpu_layers(const std::string & model_path, int n_ctx, bool kv_q8) const;

    bool decode_prompt(const std::string & text);

    // boucle de génération commune (chat, generate, continue_last) : sample
    // depuis la position courante jusqu'à EOG, n_predict ou interruption
    bool gen_loop(const token_cb & on_piece, const stop_cb & should_stop);

    // (re)construit smpl_ depuis params_ (grammaire en tête si présente)
    bool build_sampler();
};
