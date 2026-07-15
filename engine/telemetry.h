// telemetry.h — zone de télémétrie partagée du moteur (étape backoffice)
//
// Le moteur écrit son état dans un fichier mmap de taille fixe
// (/dev/shm/opti-telemetry) ; un observateur externe (backoffice/) le lit
// à son rythme. Écriture passive : de simples stores mémoire, aucun syscall
// après init(), jamais bloquant. Si personne ne lit, le coût est nul.
//
// Pas de lock : compteurs monotones, le lecteur tolère une lecture décalée
// d'un token. Layout figé (version) pour un parsing trivial côté lecteur.

#pragma once

#include <cstdint>

class Telemetry {
public:
    static constexpr int MAX_LAYERS  = 64;
    static constexpr int MAX_EXPERTS = 128;

    static const char * default_path() { return "/dev/shm/opti-telemetry"; }

    // layout exact de la zone partagée (little-endian, packé)
    struct layout {
        uint64_t magic;          // "OPTITELE"
        uint32_t version;        // 1
        uint32_t pid;
        char     model[96];      // basename du gguf
        uint32_t n_ctx;
        uint32_t n_layer;        // blocs totaux du modèle
        uint32_t n_moe_layers;   // couches MoE
        uint32_t first_moe_layer;// index absolu de la première couche MoE
        uint32_t n_expert;       // experts par couche
        uint32_t n_expert_used;  // experts actifs par token
        int32_t  n_moe_gpu;      // couches MoE dont les experts sont en VRAM
        uint32_t flags;          // bit0 = profiling actif, bit1 = cpu_moe
        uint32_t state;          // 0 idle · 1 prefill · 2 génération
        uint32_t n_past;
        uint64_t total_prompt_tokens;
        uint64_t total_gen_tokens;
        uint64_t total_prefill_us;
        uint64_t total_gen_us;
        uint32_t last_n_prompt;
        uint32_t last_n_gen;
        uint64_t last_prefill_us;
        uint64_t last_gen_us;
        uint64_t update_seq;     // heartbeat, incrémenté à chaque écriture
        // tier SSD (v2) — zéros si tier inactif
        uint64_t tier_hits;
        uint64_t tier_misses;
        uint64_t tier_bytes_read;
        uint64_t tier_resident_bytes;
        uint64_t tier_budget_bytes;
        uint64_t counts[MAX_LAYERS][MAX_EXPERTS]; // activations du router
    };
    static_assert(sizeof(layout) == 256 + MAX_LAYERS * MAX_EXPERTS * 8,
                  "layout télémétrie : offset de counts figé à 256");

    static constexpr uint64_t MAGIC = 0x454C45544954504FULL; // "OPTITELE" en LE
    static constexpr uint32_t FLAG_PROFILING = 1u << 0;
    static constexpr uint32_t FLAG_CPU_MOE   = 1u << 1;
    static constexpr uint32_t FLAG_TIER      = 1u << 2;

    ~Telemetry();

    // crée/écrase la zone et écrit le header. false = télémétrie désactivée
    // (les autres méthodes deviennent des no-op, le moteur n'est jamais gêné)
    bool init(const char * model_name, uint32_t n_ctx, uint32_t n_layer,
              uint32_t n_moe_layers, uint32_t first_moe_layer,
              uint32_t n_expert, uint32_t n_expert_used,
              int32_t n_moe_gpu, uint32_t flags);

    void begin_prefill();
    void end_prefill(uint32_t n_tokens, uint64_t us, uint32_t n_past);
    void set_generating();                         // continuation : gen sans prefill
    void set_tier(uint64_t hits, uint64_t misses, uint64_t bytes_read,
                  uint64_t resident, uint64_t budget);
    void on_gen_token(uint32_t n_past);            // un store par token généré
    void end_gen(uint32_t n_gen, uint64_t us);
    void set_n_past(uint32_t n_past);              // reset / load_session
    void count_expert(uint32_t layer, uint32_t expert);

private:
    layout * shm_ = nullptr;
    void bump() { if (shm_) shm_->update_seq++; }
};
