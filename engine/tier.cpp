#include "tier.h"

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "gguf.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <limits>
#include <thread>

static uint64_t meminfo_bytes(const char * key) {
    FILE * f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[128], fmt[64];
    snprintf(fmt, sizeof(fmt), "%s: %%" SCNu64 " kB", key);
    uint64_t kb = 0;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, fmt, &kb) == 1) break;
    }
    fclose(f);
    return kb * 1024;
}
static uint64_t mem_available_bytes() { return meminfo_bytes("MemAvailable"); }
// protection RAM : 20 % de la RAM totale doivent toujours rester disponibles
static uint64_t mem_floor_bytes() {
    static const uint64_t floor = meminfo_bytes("MemTotal") / 5;
    return floor;
}

// ── buffer type TIER_CPU (mmap NORESERVE, cf. tier.h) ──────────────────────
static const char * tier_buft_name(ggml_backend_buffer_type_t) {
    return "TIER_CPU";
}
static ggml_backend_buffer_t tier_buft_alloc(ggml_backend_buffer_type_t, size_t size) {
    void * p = mmap(nullptr, size, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) {
        fprintf(stderr, "tier: mmap NORESERVE de %.1f GB impossible\n", size / 1e9);
        return nullptr;
    }
    // enveloppé comme buffer CPU standard (host, ops CPU natifs) ; la région
    // vit jusqu'à la fin du processus — un seul modèle par processus (lock)
    return ggml_backend_cpu_buffer_from_ptr(p, size);
}
static size_t tier_buft_alignment(ggml_backend_buffer_type_t) {
    return 64;   // TENSOR_ALIGNMENT ggml
}
static bool tier_buft_is_host(ggml_backend_buffer_type_t) {
    return true;
}

ggml_backend_buffer_type_t tier_cpu_buffer_type() {
    static ggml_backend_buffer_type buft = {
        /*.iface = */ {
            /*.get_name       =*/ tier_buft_name,
            /*.alloc_buffer   =*/ tier_buft_alloc,
            /*.get_alignment  =*/ tier_buft_alignment,
            /*.get_max_size   =*/ nullptr,
            /*.get_alloc_size =*/ nullptr,
            /*.is_host        =*/ tier_buft_is_host,
        },
        /*.device  =*/ ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU),
        /*.context =*/ nullptr,
    };
    return &buft;
}

Tier::~Tier() {
    if (fd_ >= 0) close(fd_);
}

bool Tier::init(const llama_model * model, const std::string & gguf_path,
                int first_layer, int n_layer, uint64_t budget_bytes) {
    // offsets fichier depuis le header gguf (sans charger les données)
    gguf_init_params ip = { /*no_alloc =*/ true, /*ctx =*/ nullptr };
    gguf_context * g = gguf_init_from_file(gguf_path.c_str(), ip);
    if (!g) {
        fprintf(stderr, "tier: header gguf illisible (%s)\n", gguf_path.c_str());
        return false;
    }
    const uint64_t data_off = gguf_get_data_offset(g);

    static const char * parts[3] = { "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" };

    first_layer_ = first_layer;
    n_expert_    = 0;

    // première passe sur une couche pour dimensionner n_expert_
    for (int il = first_layer; il < n_layer && n_expert_ == 0; il++) {
        char name[128];
        snprintf(name, sizeof(name), "blk.%d.%s.weight", il, parts[0]);
        if (const ggml_tensor * t = llama_model_get_tensor(model, name)) {
            n_expert_ = (int) t->ne[2];
        }
    }
    if (n_expert_ == 0) {
        fprintf(stderr, "tier: aucun tenseur d'experts streamé trouvé\n");
        gguf_free(g);
        return false;
    }

    slices_.assign((size_t) (n_layer - first_layer) * n_expert_, {});

    uint64_t total_bytes = 0;
    int n_layers_managed = 0;
    for (int il = first_layer; il < n_layer; il++) {
        bool layer_ok = true;
        for (int p = 0; p < 3 && layer_ok; p++) {
            char name[128];
            snprintf(name, sizeof(name), "blk.%d.%s.weight", il, parts[p]);
            ggml_tensor * t = llama_model_get_tensor(model, name);
            const int64_t ti = gguf_find_tensor(g, name);
            if (!t || ti < 0) { layer_ok = false; break; }

            const uint64_t slice_bytes = t->nb[2];             // un expert
            const uint64_t base_off    = data_off + gguf_get_tensor_offset(g, ti);
            for (int e = 0; e < n_expert_; e++) {
                slice & s = slices_[(size_t) (il - first_layer) * n_expert_ + e];
                s.dst[p]      = (uint8_t *) t->data + (uint64_t) e * slice_bytes;
                s.file_off[p] = base_off + (uint64_t) e * slice_bytes;
                s.bytes[p]    = slice_bytes;
                total_bytes  += slice_bytes;
            }
        }
        if (layer_ok) n_layers_managed++;
    }
    gguf_free(g);

    fd_ = open(gguf_path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        fprintf(stderr, "tier: open(%s) impossible\n", gguf_path.c_str());
        slices_.clear();
        return false;
    }

    // purge le cache résiduel du chargement avant de mesurer le disponible
    posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
    const uint64_t avail = mem_available_bytes();
    const uint64_t room  = avail > mem_floor_bytes() ? avail - mem_floor_bytes() : 0;
    budget_ = budget_bytes ? std::min(budget_bytes, room) : room;
    if (budget_ < (1ull << 30)) {
        fprintf(stderr, "tier: budget RAM trop faible (%.1f GB) — abandon\n", budget_ / 1e9);
        return false;
    }

    fprintf(stderr,
            "tier: %d couches × %d experts streamés (%.1f GB), budget RAM %.1f GB\n",
            n_layers_managed, n_expert_, total_bytes / 1e9, budget_ / 1e9);
    return true;
}

void Tier::load_slice(slice & s) {
    for (int p = 0; p < 3; p++) {
        uint64_t done = 0;
        while (done < s.bytes[p]) {
            const ssize_t n = pread(fd_, s.dst[p] + done, s.bytes[p] - done,
                                    (off_t) (s.file_off[p] + done));
            if (n <= 0) {
                fprintf(stderr, "tier: pread échoué (off %" PRIu64 ")\n", s.file_off[p]);
                return;
            }
            done += (uint64_t) n;
        }
        // ne PAS laisser le noyau garder ces pages en cache : on a notre
        // propre copie sous budget — sinon le page cache double la RAM
        // consommée et le démon OOM tue le processus (vécu)
        posix_fadvise(fd_, (off_t) s.file_off[p], (off_t) s.bytes[p], POSIX_FADV_DONTNEED);
    }
    s.resident = true;
    // resident_bytes_/bytes_read_ : comptabilisés par l'appelant (mono-thread)
}

void Tier::drop_slice(slice & s) {
    // rend les pages au noyau — alignement vers l'intérieur, les pages de
    // bord partagées avec les tranches voisines restent commises (négligeable)
    const long page = sysconf(_SC_PAGESIZE);
    for (int p = 0; p < 3; p++) {
        uintptr_t beg = (uintptr_t) s.dst[p];
        uintptr_t end = beg + s.bytes[p];
        beg = (beg + page - 1) & ~(uintptr_t) (page - 1);
        end = end & ~(uintptr_t) (page - 1);
        if (end > beg) {
            madvise((void *) beg, end - beg, MADV_DONTNEED);
        }
    }
    s.resident = false;
    resident_bytes_ -= s.bytes[0] + s.bytes[1] + s.bytes[2];
}

void Tier::evict_one() {
    // LFU : la tranche résidente la plus froide (le profiling a montré
    // fréquence > récence — LRU ≤ statique)
    slice * coldest = nullptr;
    for (auto & s : slices_) {
        if (!s.resident) continue;
        if (!coldest || s.hotness < coldest->hotness) coldest = &s;
    }
    if (coldest) drop_slice(*coldest);
}

void Tier::ensure_resident(int il, const int32_t * ids, int n_ids) {
    if (slices_.empty()) return;
    const size_t row = (size_t) (il - first_layer_) * n_expert_;
    if (il < first_layer_ || row >= slices_.size()) return;

    // 1. comptage + collecte des manquantes (dédupliquées via resident)
    std::vector<slice *> missing;
    for (int i = 0; i < n_ids; i++) {
        const int32_t e = ids[i];
        if (e < 0 || e >= n_expert_) continue;
        slice & s = slices_[row + e];
        if (!s.dst[0]) continue;               // couche non gérée
        if (s.hotness < std::numeric_limits<uint32_t>::max()) s.hotness++;
        if (s.resident) {
            hits_++;
        } else if (std::find(missing.begin(), missing.end(), &s) == missing.end()) {
            misses_++;
            missing.push_back(&s);
        }
    }
    if (missing.empty()) return;

    // garde-fou runtime : si la pression système entame le plancher des 20 %,
    // on rend de la RAM tout de suite et le budget rétrécit
    if ((misses_ & 63) < (uint64_t) missing.size()) {
        const uint64_t avail = mem_available_bytes();
        if (avail < mem_floor_bytes()) {
            const uint64_t shrink = mem_floor_bytes() - avail;
            budget_ = budget_ > shrink + (1ull << 30) ? budget_ - shrink : (1ull << 30);
            fprintf(stderr, "tier: pression RAM — budget abaissé à %.1f GB\n", budget_ / 1e9);
        }
    }

    // 2. éviction (séquentielle : elle touche la comptabilité)
    for (const slice * s : missing) {
        const uint64_t need = s->bytes[0] + s->bytes[1] + s->bytes[2];
        while (resident_bytes_ + need > budget_ && resident_bytes_ > 0) {
            evict_one();
        }
        resident_bytes_ += need;   // réservé avant lecture
        bytes_read_     += need;
    }

    // 3. lectures en parallèle : les tranches sont indépendantes, le NVMe
    //    profite de la profondeur de file (recouvrement, phase 6b)
    const int n_thr = std::min((int) missing.size(), 6);
    std::vector<std::thread> workers;
    std::atomic<size_t> next{0};
    for (int t = 0; t < n_thr; t++) {
        workers.emplace_back([&] {
            for (size_t i = next.fetch_add(1); i < missing.size(); i = next.fetch_add(1)) {
                load_slice(*missing[i]);
            }
        });
    }
    for (auto & w : workers) w.join();
}

void Tier::decay_hotness() {
    for (auto & s : slices_) s.hotness >>= 1;
}
