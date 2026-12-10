// tools/vision/strata_vision_ik.cpp - strata-vision's protocol on ik_llama.cpp's mtmd, for towers PolyStrata's own
// reader does not have yet (GLM-5.3 Flash's glm5v: a GLM4V tower with a clamped SwiGLU and a padded canvas).
//
//   strata-vision-ik --mmproj <mmproj.gguf> --model <text model .gguf> [--gpu] [--threads N]
//                    [--max-tokens N] [--min-tokens N] [--flash-attn on|off|auto]
//
// The protocol is strata_vision_mtmd.cpp's (the server's Vision class speaks it):
//   prints "READY <n_embd> ik-mtmd", then per stdin line
//   ENC <image path> <output path>   ->  "OK <n_tokens> <nx> <ny> <ms>"  or  "ERR <message>"
//   QUIT
// The output file is one record: int32 {0x31455653 'SVE1', n_tokens, nx, ny, n_embd} then float32 [n_tokens][n_embd].
// ik_llama's mtmd is older than the mainline one strata_vision_mtmd.cpp is written for: the grid comes from
// mtmd_image_tokens_get_nx/ny, the bitmap helper takes no options, and there is no tiled (canvas) chunk to split.
//
// Build (against an ik_llama.cpp build tree with -DGGML_CUDA=ON): build_ik.sh beside this file.
#include "ggml.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

namespace {

constexpr int32_t kRecordMagic = 0x31455653;   // 'SVE1'

// "ENC <image> <output>": both paths may hold spaces only in the image part, so the output is the last field
bool parse_enc(const std::string& line, std::string& img, std::string& out) {
    if (line.rfind("ENC ", 0) != 0) return false;
    const std::string rest = line.substr(4);
    const size_t sp = rest.rfind(' ');
    if (sp == std::string::npos || sp == 0 || sp + 1 >= rest.size()) return false;
    img = rest.substr(0, sp);
    out = rest.substr(sp + 1);
    return true;
}

void quiet_log(ggml_log_level level, const char* text, void*) {
    if (level >= GGML_LOG_LEVEL_WARN) std::fputs(text, stderr);
}

struct ChunksDel { void operator()(mtmd_input_chunks* c) const { mtmd_input_chunks_free(c); } };
struct BitmapDel { void operator()(mtmd_bitmap* b) const { mtmd_bitmap_free(b); } };
using ChunksPtr = std::unique_ptr<mtmd_input_chunks, ChunksDel>;
using BitmapPtr = std::unique_ptr<mtmd_bitmap, BitmapDel>;

// Tokenizes one picture and runs the encoder on it.  On success `n`, `nx`, `ny` are its rows and grid and
// mtmd_get_output_embd(ctx) holds the rows; else the error.
std::string encode_one(mtmd_context* ctx, const mtmd_bitmap* bm, int& n, int& nx, int& ny) {
    ChunksPtr chunks(mtmd_input_chunks_init());
    const std::string marker = mtmd_default_marker();
    const mtmd_input_text txt{marker.c_str(), marker.size(), false, true};
    const mtmd_bitmap* bms[1] = {bm};
    if (mtmd_tokenize(ctx, chunks.get(), &txt, bms, 1) != 0) return "the image could not be preprocessed";
    const mtmd_input_chunk* ichunk = nullptr;
    for (size_t c = 0; c < mtmd_input_chunks_size(chunks.get()); ++c) {
        const mtmd_input_chunk* ch = mtmd_input_chunks_get(chunks.get(), c);
        if (mtmd_input_chunk_get_type(ch) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue;
        if (ichunk) return "the image is split into more than one chunk, which this reader cannot write";
        ichunk = ch;
    }
    if (!ichunk) return "no image chunk";
    if (mtmd_encode_chunk(ctx, ichunk) != 0) return "the vision encoder failed";
    const mtmd_image_tokens* it = mtmd_input_chunk_get_tokens_image(ichunk);
    n = (int) mtmd_input_chunk_get_n_tokens(ichunk);
    nx = (int) mtmd_image_tokens_get_nx(it);
    ny = (int) mtmd_image_tokens_get_ny(it);
    if (nx < 1 || ny < 1 || (int64_t) nx * ny != n) { nx = n; ny = 1; }   // the engine needs n % nx == 0
    return {};
}

}  // namespace

int main(int argc, char** argv) {
    std::string mmproj, model;
    bool gpu = false;
    int threads = 0, max_tokens = 0, min_tokens = 0;
    llama_flash_attn_type fa = LLAMA_FLASH_ATTN_TYPE_AUTO;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--mmproj") mmproj = next();
        else if (a == "--model") model = next();
        else if (a == "--gpu") gpu = true;
        else if (a == "--threads") threads = std::atoi(next().c_str());
        else if (a == "--max-tokens") max_tokens = std::atoi(next().c_str());
        else if (a == "--min-tokens") min_tokens = std::atoi(next().c_str());
        else if (a == "--flash-attn") {
            const std::string v = next();
            fa = v == "on" ? LLAMA_FLASH_ATTN_TYPE_ENABLED : v == "off" ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_AUTO;
        } else if (a == "--version") { std::printf("strata-vision-ik\n"); return 0; }
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (mmproj.empty() || model.empty()) {
        std::fprintf(stderr, "usage: strata-vision-ik --mmproj <mmproj.gguf> --model <model.gguf> [--gpu] [--threads N] "
                             "[--max-tokens N] [--min-tokens N] [--flash-attn on|off|auto]\n");
        return 2;
    }
    if (!gpu) setenv("CUDA_VISIBLE_DEVICES", "-1", 1);
    // ggml's backends print their device list on stdout, which the server reads for the protocol: stderr gets it.
    // ERR lines before READY still reach the server (they are printed after the restore in fail()).
    std::fflush(stdout);
    const int saved_stdout = dup(STDOUT_FILENO);
    dup2(STDERR_FILENO, STDOUT_FILENO);
    const auto fail = [&](const std::string& msg) {
        std::fflush(stdout);
        dup2(saved_stdout, STDOUT_FILENO);
        std::printf("ERR %s\n", msg.c_str());
        std::fflush(stdout);
        return 1;
    };
    llama_log_set(quiet_log, nullptr);
    llama_backend_init();

    const auto load_t0 = std::chrono::steady_clock::now();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;                                  // the tokenizer only: mtmd needs the image marker tokens
    llama_model* text = llama_model_load_from_file(model.c_str(), mp);
    if (!text) return fail("cannot open the text model " + model);

    mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = gpu;
    cp.print_timings = false;
    cp.verbosity = GGML_LOG_LEVEL_WARN;
    cp.flash_attn_type = fa;
    if (threads <= 0 && !gpu) threads = (int) std::max(1u, std::thread::hardware_concurrency() / 2);
    if (threads > 0) cp.n_threads = threads;
    if (max_tokens > 0) cp.image_max_tokens = max_tokens;
    if (min_tokens > 0) cp.image_min_tokens = min_tokens;
    mtmd_context* ctx = mtmd_init_from_file(mmproj.c_str(), text, cp);
    if (!ctx || !mtmd_support_vision(ctx)) return fail("cannot load the vision encoder " + mmproj);
    std::fprintf(stderr, "strata-vision-ik: model files loaded in %.1f s\n",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - load_t0).count());
    // the projector's output is the text model's input row; a vocab-only model may report no n_embd, so the width
    // comes from the projector file
    int n_embd = 0;
    {
        gguf_init_params gp{true, nullptr};
        gguf_context* gg = gguf_init_from_file(mmproj.c_str(), gp);
        const int k = gg ? (int) gguf_find_key(gg, "clip.vision.projection_dim") : -1;
        if (k >= 0) n_embd = (int) gguf_get_val_u32(gg, k);
        if (gg) gguf_free(gg);
    }
    if (n_embd <= 0) return fail("the vision encoder has no projection_dim");

    // Warm up at the largest picture before READY, so the encoder's GPU buffers are taken before the engine sizes its
    // expert cache from the VRAM left (the server starts this reader first).
    // The compute buffers grow to the largest graph seen and never shrink, so every shape whose graph is bigger must run
    // here: a square picture at the cap has a patch count that is a multiple of 256 and skips flash attention's K/V padding,
    // which a wide or tall picture at the cap needs (~1.8 GB more on the glm5v tower).  ~0.4 s each.
    if (gpu) {
        const auto warm_t0 = std::chrono::steady_clock::now();
        static constexpr uint32_t shapes[][2] = {{4096, 4096}, {4096, 1365}, {1365, 4096}, {4096, 2048}, {2048, 4096},
                                                 {4096, 3000}, {3000, 4096}, {4096, 1024}, {1024, 4096}};
        std::vector<unsigned char> rgb;
        int most = 0;
        for (const auto& wh : shapes) {
            rgb.assign((size_t) wh[0] * wh[1] * 3, 128);
            BitmapPtr bm(mtmd_bitmap_init(wh[0], wh[1], rgb.data()));
            int n = 0, nx = 0, ny = 0;
            const std::string err = bm ? encode_one(ctx, bm.get(), n, nx, ny) : "cannot make the warm-up picture";
            if (!err.empty()) return fail("warm-up " + std::to_string(wh[0]) + "x" + std::to_string(wh[1]) + ": " + err);
            most = std::max(most, n);
        }
        std::fprintf(stderr, "strata-vision: warmed up at %d image tokens (%zu shapes) in %.1f s\n", most,
                     sizeof shapes / sizeof shapes[0],
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - warm_t0).count());
    }
    // stdout carries the protocol alone from here
    std::fflush(stdout);
    dup2(saved_stdout, STDOUT_FILENO);
    close(saved_stdout);
    std::printf("READY %d ik-mtmd\n", n_embd);
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line == "QUIT") break;
        std::string img, out;
        if (!parse_enc(line, img, out)) { std::printf("ERR expected: ENC <image> <output>\n"); std::fflush(stdout); continue; }
        const auto t0 = std::chrono::steady_clock::now();
        BitmapPtr bm(mtmd_helper_bitmap_init_from_file(ctx, img.c_str()));
        std::string err;
        int n = 0, nx = 0, ny = 0;
        if (!bm) err = "cannot read the image " + img;
        else err = encode_one(ctx, bm.get(), n, nx, ny);
        if (err.empty()) {
            const float* embd = mtmd_get_output_embd(ctx);
            FILE* f = std::fopen(out.c_str(), "wb");
            if (!f) err = "cannot write " + out;
            else {
                const int32_t hdr[5] = {kRecordMagic, n, nx, ny, n_embd};
                const size_t vals = (size_t) n * (size_t) n_embd;
                const bool ok = std::fwrite(hdr, sizeof hdr, 1, f) == 1 && std::fwrite(embd, sizeof(float), vals, f) == vals;
                if (std::fclose(f) != 0 || !ok) err = "short write to " + out;
            }
        }
        if (err.empty())
            std::printf("OK %d %d %d %.0f\n", n, nx, ny,
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        else std::printf("ERR %s\n", err.c_str());
        std::fflush(stdout);
    }
    mtmd_free(ctx);
    llama_free_model(text);
    llama_backend_free();
    return 0;
}
