// tier.h — tier SSD→RAM explicite pour les experts routés (étape 6 / phase 9)
//
// Pour les modèles plus gros que la RAM, le mmap aveugle du noyau thrash :
// il page à la demande de chaque accès, sans rien savoir du routing. Ce tier
// le remplace pour les tenseurs d'experts streamés :
//  - au chargement, leurs pages restent virtuelles (tensor_skip_load) ;
//  - à chaque couche, le callback d'observation du graphe (topk du router,
//    calculé AVANT le matmul des experts — le scheduler coupe l'exécution au
//    nœud observé) demande ensure_resident(couche, ids) : les tranches
//    manquantes sont lues du gguf par pread, directement à leur place dans
//    le tenseur ;
//  - un budget RAM (défaut : 90 % du disponible, règle du projet) déclenche
//    l'éviction LFU-décroissante (hotness >>= 1 périodique — le profiling a
//    montré fréquence > récence) via madvise(MADV_DONTNEED).
//
// Granularité : l'expert individuel (couche, id) = tranche contiguë nb[2]
// de chacun des 3 tenseurs gate/up/down. Jamais plus fin.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct llama_model;
typedef struct ggml_backend_buffer_type * ggml_backend_buffer_type_t;

// buffer type CPU en mmap MAP_NORESERVE pour les tenseurs d'experts streamés :
// sans lui, l'allocation unique (37 GB pour GLM) dépasse RAM+swap et le noyau
// la refuse (overcommit heuristique, machine sans swap). NORESERVE = pas de
// comptabilité de commit, pages commises au premier write, madvise-ables.
ggml_backend_buffer_type_t tier_cpu_buffer_type();

class Tier {
public:
    ~Tier();

    // prépare la table des tranches pour les couches MoE [first_layer, n_layer)
    // dont les experts sont streamés. Scanne le gguf pour les offsets fichier
    // et interroge le modèle pour les pointeurs de destination.
    // budget_bytes = 0 → auto (90 % de MemAvailable).
    bool init(const llama_model * model, const std::string & gguf_path,
              int first_layer, int n_layer, uint64_t budget_bytes);

    bool active() const { return !slices_.empty(); }

    // garantit la résidence des experts `ids` de la couche `il` avant leur
    // matmul. Appelé depuis le callback d'observation du graphe.
    void ensure_resident(int il, const int32_t * ids, int n_ids);

    // vieillissement périodique des compteurs (appelé tous les N tokens)
    void decay_hotness();

    // stats pour la télémétrie
    uint64_t hits() const      { return hits_; }
    uint64_t misses() const    { return misses_; }
    uint64_t bytes_read() const{ return bytes_read_; }
    uint64_t resident_bytes() const { return resident_bytes_; }
    uint64_t budget_bytes() const   { return budget_; }

private:
    // une tranche = les 3 sous-tenseurs (gate/up/down) d'un expert d'une couche
    struct slice {
        uint8_t * dst[3]       = { nullptr, nullptr, nullptr }; // destination RAM
        uint64_t  file_off[3]  = { 0, 0, 0 };                   // offset gguf
        uint64_t  bytes[3]     = { 0, 0, 0 };
        uint32_t  hotness      = 0;
        bool      resident     = false;
    };

    void evict_one();
    void load_slice(slice & s);
    void drop_slice(slice & s);

    // indexation : slices_[ (il - first_layer_) * n_expert_ + id ]
    std::vector<slice> slices_;
    int first_layer_ = 0;
    int n_expert_    = 0;

    int      fd_       = -1;
    uint64_t budget_   = 0;
    uint64_t resident_bytes_ = 0;
    uint64_t hits_ = 0, misses_ = 0, bytes_read_ = 0;
};
