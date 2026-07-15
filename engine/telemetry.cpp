#include "telemetry.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>

Telemetry::~Telemetry() {
    if (shm_) {
        shm_->state = 0;
        bump();
        munmap(shm_, sizeof(layout));
        // le fichier reste : le lecteur garde le dernier état (pid + /proc
        // lui disent si le processus vit encore)
    }
}

bool Telemetry::init(const char * model_name, uint32_t n_ctx, uint32_t n_layer,
                     uint32_t n_moe_layers, uint32_t first_moe_layer,
                     uint32_t n_expert, uint32_t n_expert_used,
                     int32_t n_moe_gpu, uint32_t flags) {
    const int fd = open(default_path(), O_CREAT | O_RDWR, 0644);
    if (fd < 0) {
        fprintf(stderr, "telemetry: open %s impossible — désactivée\n", default_path());
        return false;
    }
    if (ftruncate(fd, sizeof(layout)) != 0) {
        close(fd);
        return false;
    }
    void * p = mmap(nullptr, sizeof(layout), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd); // le mapping survit au fd
    if (p == MAP_FAILED) {
        fprintf(stderr, "telemetry: mmap impossible — désactivée\n");
        return false;
    }

    shm_ = static_cast<layout *>(p);
    memset(shm_, 0, sizeof(layout));

    shm_->version         = 2;   // v2 : champs tier SSD
    shm_->pid             = (uint32_t) getpid();
    snprintf(shm_->model, sizeof(shm_->model), "%s", model_name);
    shm_->n_ctx           = n_ctx;
    shm_->n_layer         = n_layer;
    shm_->n_moe_layers    = n_moe_layers;
    shm_->first_moe_layer = first_moe_layer;
    shm_->n_expert        = n_expert;
    shm_->n_expert_used   = n_expert_used;
    shm_->n_moe_gpu       = n_moe_gpu;
    shm_->flags           = flags;
    shm_->magic           = MAGIC; // écrit en dernier : header complet = zone valide
    bump();
    return true;
}

void Telemetry::begin_prefill() {
    if (!shm_) return;
    shm_->state = 1;
    bump();
}

void Telemetry::end_prefill(uint32_t n_tokens, uint64_t us, uint32_t n_past) {
    if (!shm_) return;
    shm_->total_prompt_tokens += n_tokens;
    shm_->total_prefill_us    += us;
    shm_->last_n_prompt        = n_tokens;
    shm_->last_prefill_us      = us;
    shm_->n_past               = n_past;
    shm_->state                = 2;
    bump();
}

void Telemetry::set_tier(uint64_t hits, uint64_t misses, uint64_t bytes_read,
                         uint64_t resident, uint64_t budget) {
    if (!shm_) return;
    shm_->tier_hits           = hits;
    shm_->tier_misses         = misses;
    shm_->tier_bytes_read     = bytes_read;
    shm_->tier_resident_bytes = resident;
    shm_->tier_budget_bytes   = budget;
    bump();
}

void Telemetry::set_generating() {
    if (!shm_) return;
    shm_->state = 2;
    bump();
}

void Telemetry::on_gen_token(uint32_t n_past) {
    if (!shm_) return;
    shm_->total_gen_tokens++;
    shm_->n_past = n_past;
    bump();
}

void Telemetry::end_gen(uint32_t n_gen, uint64_t us) {
    if (!shm_) return;
    shm_->total_gen_us += us;
    shm_->last_n_gen    = n_gen;
    shm_->last_gen_us   = us;
    shm_->state         = 0;
    bump();
}

void Telemetry::set_n_past(uint32_t n_past) {
    if (!shm_) return;
    shm_->n_past = n_past;
    bump();
}

void Telemetry::count_expert(uint32_t layer, uint32_t expert) {
    if (!shm_ || layer >= MAX_LAYERS || expert >= MAX_EXPERTS) return;
    shm_->counts[layer][expert]++;
}
