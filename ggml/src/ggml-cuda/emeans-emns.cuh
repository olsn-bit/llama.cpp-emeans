#pragma once

// Minimal embedded .emns (EMNS0001) manifest parser, VRAM streaming loader,
// stub-pointer binder, and raw FP32 tensor reader for metadata-stub GGUFs.
// Uses only hip* APIs mapped 1:1 to cuda* in emeans-codec.cuh.

static constexpr char EMNS_MAGIC[8] = {'E','M','N','S','0','0','0','1'};

static void em_skip_ws(const char * s, size_t n, size_t & i) {
    while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
}

static bool em_parse_str(const char * s, size_t n, size_t & i, std::string & out) {
    em_skip_ws(s, n, i);
    if (i >= n || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < n && s[i] != '"') {
        if (s[i] == '\\' && i + 1 < n) { ++i; out.push_back(s[i++]); }
        else { out.push_back(s[i++]); }
    }
    if (i >= n || s[i] != '"') return false;
    ++i;
    return true;
}

static bool em_parse_u64(const char * s, size_t n, size_t & i, uint64_t & out) {
    em_skip_ws(s, n, i);
    if (i >= n || s[i] < '0' || s[i] > '9') return false;
    uint64_t v = 0;
    while (i < n && s[i] >= '0' && s[i] <= '9') v = v * 10 + (uint64_t)(s[i++] - '0');
    out = v;
    return true;
}

static bool em_skip_value(const char * s, size_t n, size_t & i) {
    em_skip_ws(s, n, i);
    if (i >= n) return false;
    if (s[i] == '"') { std::string tmp; return em_parse_str(s, n, i, tmp); }
    if (s[i] == '{' || s[i] == '[') {
        char open = s[i], close = (open == '{') ? '}' : ']';
        int depth = 0;
        while (i < n) {
            if (s[i] == '"') { std::string tmp; if (!em_parse_str(s, n, i, tmp)) return false; continue; }
            if (s[i] == open) ++depth;
            else if (s[i] == close && --depth == 0) { ++i; return true; }
            ++i;
        }
        return false;
    }
    while (i < n && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
    return true;
}

static bool em_parse_manifest(const std::string & json, std::unordered_map<std::string, EmTensor> & out) {
    const char * s = json.c_str();
    const size_t n = json.size();
    const size_t pos = json.find("\"tensors\"");
    if (pos == std::string::npos) return false;
    size_t i = pos + 9;
    em_skip_ws(s, n, i);
    if (i >= n || s[i] != ':') return false;
    ++i;
    em_skip_ws(s, n, i);
    if (i >= n || s[i] != '[') return false;
    ++i;

    while (i < n) {
        em_skip_ws(s, n, i);
        if (i < n && s[i] == ']') { ++i; return true; }
        if (i >= n || s[i] != '{') return false;
        ++i;
        EmTensor t;
        while (i < n) {
            em_skip_ws(s, n, i);
            if (i >= n) return false;
            if (s[i] == '}') { ++i; break; }
            std::string key;
            if (!em_parse_str(s, n, i, key)) return false;
            em_skip_ws(s, n, i);
            if (i >= n || s[i] != ':') return false;
            ++i;
            if (key == "name") {
                if (!em_parse_str(s, n, i, t.name)) return false;
            } else if (key == "fmt") {
                uint64_t v = 0;
                if (!em_parse_u64(s, n, i, v)) return false;
                t.fmt = (uint32_t)v;
            } else if (key == "hadamard") {
                uint64_t v = 0;
                if (!em_parse_u64(s, n, i, v)) return false;
                t.hadamard = (v != 0);
            } else if (key == "shape") {
                em_skip_ws(s, n, i);
                if (i >= n || s[i] != '[') return false;
                ++i;
                while (i < n) {
                    em_skip_ws(s, n, i);
                    if (i >= n) return false;
                    if (s[i] == ']') { ++i; break; }
                    uint64_t d = 0;
                    if (!em_parse_u64(s, n, i, d)) return false;
                    t.shape.push_back((int64_t)d);
                    em_skip_ws(s, n, i);
                    if (i < n && s[i] == ',') ++i;
                }
            } else if (key == "planes") {
                em_skip_ws(s, n, i);
                if (i >= n || s[i] != '{') return false;
                ++i;
                while (i < n) {
                    em_skip_ws(s, n, i);
                    if (i >= n) return false;
                    if (s[i] == '}') { ++i; break; }
                    std::string pkey;
                    if (!em_parse_str(s, n, i, pkey)) return false;
                    em_skip_ws(s, n, i);
                    if (i >= n || s[i] != ':') return false;
                    ++i;
                    em_skip_ws(s, n, i);
                    if (i >= n || s[i] != '[') return false;
                    ++i;
                    EmPlane pl;
                    if (!em_parse_u64(s, n, i, pl.offset)) return false;
                    em_skip_ws(s, n, i);
                    if (i >= n || s[i] != ',') return false;
                    ++i;
                    if (!em_parse_u64(s, n, i, pl.nbytes)) return false;
                    em_skip_ws(s, n, i);
                    if (i >= n || s[i] != ']') return false;
                    ++i;
                    t.planes[pkey] = pl;
                    em_skip_ws(s, n, i);
                    if (i < n && s[i] == ',') ++i;
                }
            } else {
                if (!em_skip_value(s, n, i)) return false;
            }
            em_skip_ws(s, n, i);
            if (i < n && s[i] == ',') ++i;
        }
        t.is_w13 = false;
        out[t.name] = std::move(t);
        em_skip_ws(s, n, i);
        if (i < n && s[i] == ',') ++i;
    }
    return false;
}

static std::string map_gguf_to_emns(const char * gguf_name) {
    if (!gguf_name) return "";
    std::string g(gguf_name);
    if (g == "token_embd.weight") return "model.llm.embed.weight";
    if (g == "output.weight")     return "model.llm.unembed.weight";
    if (g.rfind("blk.", 0) != 0)  return "";

    size_t dot2 = g.find('.', 4);
    if (dot2 == std::string::npos) return "";
    std::string idx = g.substr(4, dot2 - 4);
    std::string suf = g.substr(dot2 + 1);
    std::string pfx = "model.llm.layers." + idx + ".";

    if (suf == "attn_q.weight")            return pfx + "attn.wq_du.weight";
    if (suf == "attn_k.weight")            return pfx + "attn.wk_dv.weight";
    if (suf == "attn_v.weight")            return pfx + "attn.wv_dv.weight";
    if (suf == "attn_output.weight")       return pfx + "attn.wo_ud.weight";
    if (suf == "attn_gate.weight")         return pfx + "attn.gate_attn.weight";
    if (suf == "attn_rel.weight")          return pfx + "attn.wr_du.weight";
    if (suf == "ffn_gate_up_exps.weight")  return pfx + "mlp.experts.w13_weight";
    if (suf == "ffn_down_exps.weight")     return pfx + "mlp.experts.w2_weight";

    auto map_ctrl = [&](const char * g_ctrl, const char * e_ctrl) -> std::string {
        std::string base = std::string("loop_") + g_ctrl + "_ctrl_";
        if (suf == base + "down.weight")   return pfx + "controllers." + e_ctrl + ".down_weight";
        if (suf == base + "gain.weight")   return pfx + "controllers." + e_ctrl + ".gain_weight";
        if (suf == base + "forget.weight") return pfx + "controllers." + e_ctrl + ".forget_weight";
        return "";
    };
    if (auto r = map_ctrl("q",   "attn"); !r.empty()) return r;
    if (auto r = map_ctrl("k",   "k");    !r.empty()) return r;
    if (auto r = map_ctrl("v",   "v");    !r.empty()) return r;
    if (auto r = map_ctrl("ffn", "mlp");  !r.empty()) return r;
    return "";
}

static inline bool emns_ptr_in_stub_range(const EmnsState & st, const void * ptr) {
    if (!ptr || !st.stub_base) return false;
    const uint8_t * p = (const uint8_t *)ptr;
    return p >= st.stub_base && p < st.stub_base + EmnsState::MAX_STUBS * EmnsState::STUB_STRIDE;
}

extern "C" {

bool ggml_cuda_emeans_init(const char * emns_path) {
    if (!emns_path || !emns_path[0]) return false;
    try {
        auto & st = emns_state();
        std::lock_guard<std::mutex> lock(st.emns_mtx);
        if (st.emns_loaded && st.emns_loaded_path == emns_path) {
            return true;
        }

        FILE * f = fopen(emns_path, "rb");
        if (!f) {
            fprintf(stderr, "[emeans] ERROR: cannot open '%s'\n", emns_path);
            return false;
        }
        char magic[8];
        uint64_t manifest_len = 0;
        if (fread(magic, 1, 8, f) != 8 || memcmp(magic, EMNS_MAGIC, 8) != 0 ||
            fread(&manifest_len, 8, 1, f) != 1 || manifest_len == 0 || manifest_len > (64ULL << 20)) {
            fprintf(stderr, "[emeans] ERROR: invalid .emns header in '%s'\n", emns_path);
            fclose(f);
            return false;
        }
        std::string mjson(manifest_len, '\0');
        if (fread(&mjson[0], 1, manifest_len, f) != manifest_len) {
            fclose(f);
            return false;
        }
        uint64_t hdr_end = 16 + manifest_len;
        uint64_t data_base = (hdr_end + 63ULL) & ~63ULL;
#if defined(_WIN32)
        _fseeki64(f, 0, SEEK_END);
        int64_t raw_size = _ftelli64(f);
        _fseeki64(f, (long long)data_base, SEEK_SET);
#else
        fseeko(f, 0, SEEK_END);
        int64_t raw_size = (int64_t)ftello(f);
        fseeko(f, (off_t)data_base, SEEK_SET);
#endif
        if (raw_size <= 0 || (uint64_t)raw_size <= data_base) {
            fprintf(stderr, "[emeans] ERROR: truncated .emns file '%s'\n", emns_path);
            fclose(f);
            return false;
        }
        uint64_t data_bytes = (uint64_t)raw_size - data_base;

        std::unordered_map<std::string, EmTensor> parsed_tensors;
        if (!em_parse_manifest(mjson, parsed_tensors)) {
            fprintf(stderr, "[emeans] ERROR: failed to parse manifest\n");
            fclose(f);
            return false;
        }
        for (const auto & kv : parsed_tensors) {
            for (const auto & pk : kv.second.planes) {
                if (pk.second.offset > data_bytes || pk.second.nbytes > data_bytes - pk.second.offset) {
                    fprintf(stderr, "[emeans] ERROR: plane '%s.%s' out of bounds (off=%llu, nbytes=%llu, data=%llu)\n",
                            kv.first.c_str(), pk.first.c_str(),
                            (unsigned long long)pk.second.offset,
                            (unsigned long long)pk.second.nbytes,
                            (unsigned long long)data_bytes);
                    fclose(f);
                    return false;
                }
            }
        }

        // Evict stale stub pointers before replacing .emns tensors (leaves native GGUF registrations intact)
        for (auto it = st.native_ptr_map.begin(); it != st.native_ptr_map.end(); ) {
            if (emns_ptr_in_stub_range(st, it->first)) {
                it = st.native_ptr_map.erase(it);
            } else {
                ++it;
            }
        }
        st.emns_tensors = std::move(parsed_tensors);

        if (st.emns_d_blob) { (void)hipFree(st.emns_d_blob); st.emns_d_blob = nullptr; }
        hipError_t err = hipMalloc((void **)&st.emns_d_blob, data_bytes);
        if (err != hipSuccess) {
            fprintf(stderr, "[emeans] ERROR: device alloc(%.3f GiB) failed: %s\n",
                    data_bytes / 1073741824.0, hipGetErrorString(err));
            fclose(f);
            return false;
        }
        st.emns_data_bytes = data_bytes;

        const size_t CHUNK = 64ULL << 20;
        std::vector<uint8_t> h_buf(CHUNK);
        uint64_t done = 0;
        while (done < data_bytes) {
            size_t want = (size_t)((data_bytes - done < CHUNK) ? (data_bytes - done) : CHUNK);
            size_t got = fread(h_buf.data(), 1, want, f);
            if (got != want) {
                fprintf(stderr, "[emeans] ERROR: short read at %llu / %llu\n",
                        (unsigned long long)done, (unsigned long long)data_bytes);
                (void)hipFree(st.emns_d_blob); st.emns_d_blob = nullptr;
                fclose(f);
                return false;
            }
            err = hipMemcpy(st.emns_d_blob + done, h_buf.data(), got, hipMemcpyHostToDevice);
            if (err != hipSuccess) {
                fprintf(stderr, "[emeans] ERROR: device memcpy failed: %s\n", hipGetErrorString(err));
                (void)hipFree(st.emns_d_blob); st.emns_d_blob = nullptr;
                fclose(f);
                return false;
            }
            done += got;
        }
        fclose(f);

        for (auto & kv : st.emns_tensors) {
            for (auto & pk : kv.second.planes) {
                pk.second.d_ptr = st.emns_d_blob + pk.second.offset;
            }
        }

        st.emns_loaded = true;
        st.emns_loaded_path = emns_path;
        st.stub_used = 0;
        fprintf(stderr, "[emeans] Loaded '%s': %.4f GiB (%zu tensors) into contiguous GPU VRAM\n",
                emns_path, data_bytes / 1073741824.0, st.emns_tensors.size());
        return true;
    } catch (...) {
        fprintf(stderr, "[emeans] ERROR: unexpected exception in ggml_cuda_emeans_init\n");
        return false;
    }
}

ggml_backend_buffer_t ggml_cuda_emeans_get_stub_buffer(ggml_backend_buffer_type_t buft) {
    auto & st = emns_state();
    std::lock_guard<std::mutex> lock(st.emns_mtx);
    if (!st.emns_loaded || !buft) return nullptr;
    if (!st.stub_buf) {
        st.stub_buf = ggml_backend_buft_alloc_buffer(buft, EmnsState::MAX_STUBS * EmnsState::STUB_STRIDE);
        if (!st.stub_buf) return nullptr;
        ggml_backend_buffer_set_usage(st.stub_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        st.stub_base = (uint8_t *)ggml_backend_buffer_get_base(st.stub_buf);
    }
    return st.stub_buf;
}

void * ggml_cuda_emeans_bind_tensor(const char * gguf_name, int64_t ne0, int64_t ne1, int64_t ne2) {
    auto & st = emns_state();
    std::lock_guard<std::mutex> lock(st.emns_mtx);
    if (!st.emns_loaded || !st.stub_base || !gguf_name) return nullptr;

    std::string ename = map_gguf_to_emns(gguf_name);
    auto it = ename.empty() ? st.emns_tensors.end() : st.emns_tensors.find(ename);
    if (it == st.emns_tensors.end()) {
        it = st.emns_tensors.find(std::string(gguf_name));
    }
    if (it == st.emns_tensors.end()) return nullptr;
    const EmTensor & em = it->second;

    const EmFmtDesc * d = em_fmt_desc(em.fmt);
    if (!d) return nullptr;
    if (em.shape.size() == 2 && !d->dense_ok) {
        fprintf(stderr, "[emeans] WARN: unsupported 2D fmt=%u for %s\n", em.fmt, gguf_name);
        return nullptr;
    }
    if (ne0 <= 0 || ne1 <= 0 || ne2 <= 0 || (ne0 % d->k_align) != 0) {
        fprintf(stderr, "[emeans] WARN: shape/K alignment mismatch [%lld,%lld,%lld] (align=%u) for %s\n",
                (long long)ne0, (long long)ne1, (long long)ne2, d->k_align, gguf_name);
        return nullptr;
    }

    auto has_plane = [&](const char * pname, uint64_t min_bytes) -> bool {
        if (!pname) return true;
        auto pit = em.planes.find(pname);
        return pit != em.planes.end() && pit->second.d_ptr != nullptr && pit->second.nbytes >= min_bytes;
    };
    const bool has_remap = (em.shape.size() == 3 && em.plane("remap") != nullptr);
    const int64_t eff_ne2 = has_remap ? em.shape[0] : ne2;
    if (has_remap && (eff_ne2 <= 0 || eff_ne2 > ne2 || !has_plane("remap", (uint64_t)ne2 * sizeof(int32_t)))) {
        fprintf(stderr, "[emeans] WARN: invalid remap plane for %s (eff_ne2=%lld, ne2=%lld)\n",
                gguf_name, (long long)eff_ne2, (long long)ne2);
        return nullptr;
    }

    const uint64_t n_rows_total = (uint64_t)ne1 * (uint64_t)eff_ne2;
    const uint64_t k_u64 = (uint64_t)ne0;
    const bool planes_ok =
        has_plane(d->pkeys[0], n_rows_total * (k_u64 / d->lo_div)) &&
        (!d->pkeys[1] || has_plane(d->pkeys[1], n_rows_total * (k_u64 / d->hi_div))) &&
        has_plane(d->pkeys[2], n_rows_total * (k_u64 / d->sc_div) * 2ULL) &&
        (!d->pkeys[3] || has_plane(d->pkeys[3], (uint64_t)eff_ne2 * (uint64_t)d->lut_bytes));
    if (!planes_ok) {
        fprintf(stderr, "[emeans] WARN: missing/truncated planes for %s (fmt=%u)\n", gguf_name, em.fmt);
        return nullptr;
    }

    if (em.shape.size() == 2) {
        if (em.shape[0] != ne1 || em.shape[1] != ne0 || ne2 != 1) {
            fprintf(stderr, "[emeans] WARN: shape mismatch for %s: ggml=[%lld,%lld,%lld] vs emns=[%lld,%lld]\n",
                    gguf_name, (long long)ne0, (long long)ne1, (long long)ne2,
                    (long long)em.shape[0], (long long)em.shape[1]);
            return nullptr;
        }
    } else if (em.shape.size() == 3) {
        if ((!has_remap && em.shape[0] != ne2) || em.shape[1] != ne1 || em.shape[2] != ne0) {
            fprintf(stderr, "[emeans] WARN: shape mismatch for %s: ggml=[%lld,%lld,%lld] vs emns=[%lld,%lld,%lld]\n",
                    gguf_name, (long long)ne0, (long long)ne1, (long long)ne2,
                    (long long)em.shape[0], (long long)em.shape[1], (long long)em.shape[2]);
            return nullptr;
        }
    } else {
        return nullptr;
    }

    if (st.stub_used >= EmnsState::MAX_STUBS) return nullptr;
    void * stub_ptr = st.stub_base + st.stub_used * EmnsState::STUB_STRIDE;
    st.stub_used++;
    st.native_ptr_map[stub_ptr] = &em;
    return stub_ptr;
}

bool ggml_cuda_emeans_is_stub(const void * ptr) {
    auto & st = emns_state();
    return st.emns_loaded && emns_ptr_in_stub_range(st, ptr);
}

size_t ggml_cuda_emeans_copy_raw_tensor(const char * gguf_name, float * dst_f32, size_t max_elems, int loop_start) {
    if (!gguf_name || !dst_f32 || max_elems == 0) return 0;
    auto & st = emns_state();
    std::lock_guard<std::mutex> lock(st.emns_mtx);
    if (!st.emns_loaded) return 0;

    auto get_raw_plane = [&](const std::string & ename, const EmTensor ** out_em, const EmPlane ** out_plane) -> bool {
        auto it = st.emns_tensors.find(ename);
        if (it == st.emns_tensors.end()) return false;
        const EmTensor & em = it->second;
        if (em.fmt != EM_FMT_FP32) return false;
        auto pit = em.planes.find("data");
        if (pit == em.planes.end() || !pit->second.d_ptr || pit->second.nbytes == 0 || (pit->second.nbytes % sizeof(float)) != 0) {
            return false;
        }
        *out_em = &em;
        *out_plane = &pit->second;
        return true;
    };

    auto copy_direct = [&](const std::string & ename) -> size_t {
        const EmTensor * em = nullptr;
        const EmPlane * pl = nullptr;
        if (!get_raw_plane(ename, &em, &pl)) return 0;
        const size_t n_elems = (size_t)(pl->nbytes / sizeof(float));
        if (n_elems > max_elems) return 0;
        if (hipMemcpy(dst_f32, pl->d_ptr, pl->nbytes, hipMemcpyDeviceToHost) != hipSuccess) return 0;
        return n_elems;
    };

    std::string g(gguf_name);
    if (g == "output_norm.weight")      return copy_direct("model.llm.norm.weight");
    if (g == "output_res_query.weight") return copy_direct("model.llm.attn_res.output_query");
    if (g == "token_embd_norm.weight")  return copy_direct("model.llm.embed_norm.weight");

    if (g.rfind("blk.", 0) == 0) {
        size_t dot2 = g.find('.', 4);
        if (dot2 != std::string::npos) {
            std::string idx_str = g.substr(4, dot2 - 4);
            std::string suf = g.substr(dot2 + 1);
            int bid = -1;
            try { bid = std::stoi(idx_str); } catch (...) { bid = -1; }
            std::string pfx = "model.llm.layers." + idx_str + ".";

            if (suf == "loop_msg_query.weight") {
                if (bid < 0 || loop_start < 0 || bid < loop_start) return 0;
                const EmTensor * em_q = nullptr, * em_kv = nullptr;
                const EmPlane * pl_q = nullptr, * pl_kv = nullptr;
                if (!get_raw_plane("model.llm.middle_cycle_cross_pass_queries", &em_q, &pl_q) ||
                    !get_raw_plane("model.llm.middle_cycle_cross_pass_kv_queries", &em_kv, &pl_kv)) {
                    return 0;
                }
                if (em_q->shape.size() != 2 || em_kv->shape.size() != 2 ||
                    em_q->shape[0] != em_kv->shape[0] || em_q->shape[1] != em_kv->shape[1]) {
                    return 0;
                }
                const int64_t i = (int64_t)(bid - loop_start);
                if (2 * i + 1 >= em_q->shape[0]) return 0;
                const size_t D = (size_t)em_q->shape[1];
                if (4 * D > max_elems || (size_t)(2 * i + 2) * D * sizeof(float) > pl_q->nbytes ||
                    (size_t)(2 * i + 2) * D * sizeof(float) > pl_kv->nbytes) {
                    return 0;
                }
                const size_t row_bytes = D * sizeof(float);
                const uint8_t * q_base  = (const uint8_t *)pl_q->d_ptr;
                const uint8_t * kv_base = (const uint8_t *)pl_kv->d_ptr;
                if (hipMemcpy(dst_f32 + 0 * D, q_base  + (2 * i)     * row_bytes, row_bytes, hipMemcpyDeviceToHost) != hipSuccess ||
                    hipMemcpy(dst_f32 + 1 * D, kv_base + (2 * i)     * row_bytes, row_bytes, hipMemcpyDeviceToHost) != hipSuccess ||
                    hipMemcpy(dst_f32 + 2 * D, kv_base + (2 * i + 1) * row_bytes, row_bytes, hipMemcpyDeviceToHost) != hipSuccess ||
                    hipMemcpy(dst_f32 + 3 * D, q_base  + (2 * i + 1) * row_bytes, row_bytes, hipMemcpyDeviceToHost) != hipSuccess) {
                    return 0;
                }
                return 4 * D;
            }

            if (suf == "attn_k_conv.weight" || suf == "attn_v_conv.weight") {
                const char * kv_c = (suf == "attn_k_conv.weight") ? "k" : "v";
                size_t got = copy_direct(pfx + "attn." + kv_c + "_sconv.weight");
                if (got > 0) return got;
                const EmTensor * em = nullptr;
                const EmPlane * pl = nullptr;
                if (!get_raw_plane(pfx + "attn." + kv_c + "_sconv.static_w", &em, &pl)) return 0;
                if (em->shape.size() != 2) return 0;
                const size_t K = (size_t)em->shape[0];
                const size_t C = (size_t)em->shape[1];
                const size_t n_elems = K * C;
                if (n_elems == 0 || n_elems > max_elems || n_elems * sizeof(float) != pl->nbytes) return 0;
                std::vector<float> tmp(n_elems);
                if (hipMemcpy(tmp.data(), pl->d_ptr, pl->nbytes, hipMemcpyDeviceToHost) != hipSuccess) return 0;
                for (size_t c = 0; c < C; ++c) {
                    for (size_t k = 0; k < K; ++k) {
                        dst_f32[c * K + k] = tmp[(K - 1 - k) * C + c];
                    }
                }
                return n_elems;
            }

            if (suf == "attn_rel_bias.weight") {
                const EmTensor * em = nullptr;
                const EmPlane * pl = nullptr;
                if (!get_raw_plane(pfx + "attn.rel_logits_proj.proj", &em, &pl)) return 0;
                if (em->shape.size() != 2) return 0;
                const size_t R = (size_t)em->shape[0];
                const size_t C = (size_t)em->shape[1];
                const size_t n_elems = R * C;
                if (n_elems == 0 || n_elems > max_elems || n_elems * sizeof(float) != pl->nbytes) return 0;
                std::vector<float> tmp(n_elems);
                if (hipMemcpy(tmp.data(), pl->d_ptr, pl->nbytes, hipMemcpyDeviceToHost) != hipSuccess) return 0;
                for (size_t c = 0; c < C; ++c) {
                    for (size_t r = 0; r < R; ++r) {
                        dst_f32[c * R + r] = tmp[r * C + c];
                    }
                }
                return n_elems;
            }

            if (suf == "attn_res_query.weight") {
                if (bid < 1) return 0;
                return copy_direct("model.llm.attn_res.attn_queries." + std::to_string(bid - 1));
            }
            if (suf == "ffn_res_query.weight")    return copy_direct("model.llm.attn_res.mlp_queries." + idx_str);
            if (suf == "attn_norm.weight")        return copy_direct(pfx + "attn_norm.weight");
            if (suf == "attn_q_inp_norm.weight")  return copy_direct(pfx + "q_input_norm.weight");
            if (suf == "attn_k_inp_norm.weight")  return copy_direct(pfx + "k_input_norm.weight");
            if (suf == "attn_v_inp_norm.weight")  return copy_direct(pfx + "v_input_norm.weight");
            if (suf == "ffn_norm.weight")         return copy_direct(pfx + "mlp_norm.weight");
            if (suf == "exp_probs_b.bias")        return copy_direct(pfx + "mlp.gate.bias");
            if (suf == "ffn_gate_inp.weight")     return copy_direct(pfx + "mlp.gate.weight");
            if (suf == "attn_post_conv.weight")   return copy_direct(pfx + "attn_sconv.weight");
            if (suf == "ffn_post_conv.weight")    return copy_direct(pfx + "mlp_sconv.weight");
            if (suf == "attn_q_clip.weight")      return copy_direct(pfx + "attn.q_l2_clip.scale");
            if (suf == "attn_rel_clip.weight")    return copy_direct(pfx + "attn.rel_l2_clip.scale");
            if (suf == "attn_sink_proj.weight")   return copy_direct(pfx + "attn.attn_sink_proj.weight");
            if (suf == "attn_k_conv_proj.weight") return copy_direct(pfx + "attn.k_sconv.weight_proj");
            if (suf == "attn_v_conv_proj.weight") return copy_direct(pfx + "attn.v_sconv.weight_proj");
        }
    }

    return copy_direct(g);
}

} // extern "C"
