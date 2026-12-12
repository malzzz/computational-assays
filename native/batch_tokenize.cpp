// Vocabulary-only batch tokenizer for the pinned llama.cpp runtime.
//
// Loads only the GGUF vocabulary (vocab_only = true: no weights, no compute,
// no inference) and answers requests on stdin:
//
//   T <parse_special 0|1> <nbytes>\n<nbytes raw bytes>   ->  "<n> <id> <id> ...\n"
//   V\n                                                  ->  "<n_vocab>\n" then one line
//                                                            per id: "<id> <attr> <hex piece bytes>\n"
//   Q\n                                                  ->  exit
//
// The piece bytes are llama_token_to_piece(..., lstrip=0, special=true), i.e.
// the exact bytes each token contributes to detokenized text.
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

static void quiet_log(enum ggml_log_level, const char *, void *) {}

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s MODEL.gguf\n", argv[0]);
        return 2;
    }
    llama_log_set(quiet_log, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        std::fprintf(stderr, "failed to load vocabulary from %s\n", argv[1]);
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::ios::sync_with_stdio(false);
    std::string line;
    std::vector<llama_token> toks;
    std::vector<char> buf(256);
    while (std::getline(std::cin, line)) {
        if (line == "Q") {
            break;
        }
        if (line == "V") {
            const int n = llama_vocab_n_tokens(vocab);
            std::cout << n << "\n";
            for (int id = 0; id < n; ++id) {
                int r = llama_token_to_piece(vocab, id, buf.data(), (int) buf.size(), 0, true);
                if (r < 0) {
                    buf.resize(-r);
                    r = llama_token_to_piece(vocab, id, buf.data(), (int) buf.size(), 0, true);
                }
                std::cout << id << " " << (int) llama_vocab_get_attr(vocab, id) << " ";
                static const char * hex = "0123456789abcdef";
                for (int k = 0; k < r; ++k) {
                    unsigned char c = (unsigned char) buf[k];
                    std::cout << hex[c >> 4] << hex[c & 15];
                }
                std::cout << "\n";
            }
            std::cout.flush();
            continue;
        }
        if (line.size() < 2 || line[0] != 'T') {
            std::fprintf(stderr, "bad request\n");
            return 3;
        }
        int special = 0;
        long nbytes = 0;
        if (std::sscanf(line.c_str(), "T %d %ld", &special, &nbytes) != 2 || nbytes < 0) {
            std::fprintf(stderr, "bad header\n");
            return 3;
        }
        std::string text((size_t) nbytes, '\0');
        if (nbytes > 0 && !std::cin.read(&text[0], nbytes)) {
            std::fprintf(stderr, "short read\n");
            return 3;
        }
        int cap = (int) nbytes + 16;
        toks.resize(cap);
        int n = llama_tokenize(vocab, text.data(), (int) nbytes, toks.data(), cap, false, special != 0);
        if (n < 0) {
            toks.resize(-n);
            n = llama_tokenize(vocab, text.data(), (int) nbytes, toks.data(), -n, false, special != 0);
        }
        std::cout << n;
        for (int i = 0; i < n; ++i) {
            std::cout << " " << toks[i];
        }
        std::cout << "\n";
        std::cout.flush();
    }
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
