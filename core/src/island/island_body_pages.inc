// ZIB1 v5. 熔入本翻译单元以共用 v2 的字节序、CRC、Lorenzo 和块压缩实现。
// 目录在压缩索引尾部，按控制网行优先排列，随后是湖号顺序。偏移由已验长度累加。
struct IslandBodyPages {
    static constexpr int side = 32;
    static constexpr double scale[] = {500., 1000., 1000., 100., 100., 100.};
    struct Page {
        size_t offset = 0, length = 0;
        uint32_t crc = 0;
        std::once_flag once;
        std::atomic<bool> ready{false};
    };
    std::vector<Page> directory;
    IslandBody3D::ArchiveRead read;
    size_t index_bytes, grid_count = 0;
    std::atomic<size_t> bytes, grids{0}, basins{0};
    int rows = 0, cols = 0, across = 0;
    // 样条按全岛步长直接寻址。预留固定槽，发布后不再扩容或改写已读页。
    std::array<std::vector<float>, 6> fields;
    std::vector<std::unique_ptr<ContinuousLake>> lakes;

    IslandBodyPages(size_t n, size_t header, IslandBody3D::ArchiveRead source)
        : directory(n), read(std::move(source)), index_bytes(header), bytes(header) {}

    void prepare(const IslandBody3D& body) {
        rows = body.rows;
        cols = body.cols;
        across = (cols + side - 1) / side;
        grid_count = size_t(across) * ((rows + side - 1) / side);
        if (grid_count + body.lakes.size() != directory.size() ||
            size_t(rows) * cols > zib_payload_limit / (6 * sizeof(float)))
            throw std::invalid_argument("ZIB1 分页数量或尺寸无效");
        for (auto& f : fields) f.resize(size_t(rows) * cols);
        lakes.resize(body.lakes.size());
    }

    template<class Load>
    void demand(size_t id, size_t limit, Load load) {
        auto& page = directory.at(id);
        if (page.ready.load(std::memory_order_acquire)) return;
        std::call_once(page.once, [&] {
            const auto packed = read(page.offset, page.length);
            size_t pos = 0;
            if (packed.size() != page.length || compute_crc32(packed.data(), packed.size()) != page.crc ||
                pod_read<uint32_t>(packed.data(), packed.size(), pos) > limit)
                throw std::invalid_argument("ZIB1 局部页校验失败");
            load(lzss_decompress(packed.data(), packed.size(), true));
            bytes += packed.size();
            ++(id < grid_count ? grids : basins);
            page.ready.store(true, std::memory_order_release);
        });
    }

    void grid(int r, int c) {
        const int y = r * side, x = c * side;
        const int h = std::min(rows - y, side), w = std::min(cols - x, side);
        demand(size_t(r) * across + c, 6 * h * w * 10, [&](const auto& raw) {
            size_t pos = 0;
            for (size_t k = 0; k < fields.size(); ++k) {
                const auto local = decode_field_lorenzo(raw.data(), raw.size(), pos, h, w, scale[k]);
                for (int j = 0; j < h; ++j)
                    std::copy_n(local.data() + j * w, w, fields[k].data() + (y + j) * cols + x);
            }
            if (pos != raw.size()) throw std::invalid_argument("ZIB1 控制页尾部多余字节");
        });
    }

    void ensure(double u, double v, double pad) {
        // 与 SplinePatch 相同的 4×4 支撑域，包含山脊环与上坡物源采样。
        auto knot = [](double a, int n) {
            return int(std::clamp(a, 1., std::max(1., double(n - 3) - 1e-7)));
        };
        const int first = (knot(u - pad, cols) - 1) / side, last = (knot(u + pad, cols) + 2) / side;
        const int top = (knot(v - pad, rows) - 1) / side, bottom = (knot(v + pad, rows) + 2) / side;
        for (int r = top; r <= bottom; ++r)
            for (int c = first; c <= last; ++c) grid(r, c);
    }

    const ContinuousLake& lake(size_t id, const ContinuousLake& stub) {
        demand(grid_count + id, 16u << 20, [&](const auto& raw) {
            auto result = std::make_unique<ContinuousLake>(stub);
            auto& basin = result->basin;
            const size_t count = size_t(basin.rows) * basin.cols;
            size_t pos = (count + 7) / 8;
            if (pos > raw.size()) throw std::invalid_argument("ZIB1 湖盆页截断");
            basin.exterior.resize(count);
            for (size_t i = 0; i < count; ++i) basin.exterior[i] = (raw[i / 8] >> (i % 8)) & 1u;
            auto& a = result->access;
            for (auto* f : {&a.head, &a.spill_loss})
                *f = decode_field_lorenzo(raw.data(), raw.size(), pos, a.rows, a.cols, ContinuousLake::access_archive_scale);
            for (size_t i = 0; i < stub.core_pts.size(); ++i) {
                const auto pair = pod_read<std::array<double, 2>>(raw.data(), raw.size(), pos);
                if (!std::isfinite(pair[0]) || !std::isfinite(pair[1]))
                    throw std::invalid_argument("ZIB1 湖心连通值无效");
                result->core_access_m.push_back(pair);
            }
            if (pos != raw.size()) throw std::invalid_argument("ZIB1 湖盆页尾部多余字节");
            lakes[id] = std::move(result);
        });
        return *lakes[id];
    }

    static void pack_fields(const IslandBody3D& b, std::vector<std::vector<uint8_t>>& blocks) {
        const std::vector<float>* source[] = {&b.ctrl_rock_m, &b.ctrl_soil_m, &b.ctrl_alluvium_m,
                                               &b.ctrl_strat_top_m, &b.ctrl_skel_top_m, &b.ctrl_wt_m};
        for (int y = 0; y < b.rows; y += side) for (int x = 0; x < b.cols; x += side) {
            const int h = std::min(side, b.rows - y), w = std::min(side, b.cols - x);
            std::vector<float> local(h * w);
            std::vector<uint8_t> raw;
            for (size_t k = 0; k < 6; ++k) {
                if (source[k]->size() != size_t(b.rows) * b.cols)
                    throw std::invalid_argument("ZIB1 控制场尺寸不符");
                for (int j = 0; j < h; ++j)
                    std::copy_n(source[k]->data() + (y + j) * b.cols + x, w, local.data() + j * w);
                encode_field_lorenzo(raw, local, h, w, scale[k]);
            }
            blocks.push_back(lzss_pack_blocks(raw));
        }
    }
};

ZibPageStats IslandBody3D::page_stats() const {
    if (!pages) return {};
    return {pages->index_bytes, pages->bytes.load(), pages->grid_count, pages->lakes.size(),
            pages->grids.load(), pages->basins.load()};
}

const ContinuousLake& IslandBody3D::spatial_lake(size_t id) const {
    const auto& stub = lakes.at(id);
    return pages ? pages->lake(id, stub) : stub;
}

IslandBody3D IslandBody3D::open_zib1(size_t length, ArchiveRead read, const ArchiveCheck& check) {
    if (length < 16 || !read) throw std::invalid_argument("ZIB1 索引头截断");
    const auto head = read(0, 16);
    if (head.size() != 16 || std::memcmp(head.data(), "ZIB1", 4))
        throw std::invalid_argument("ZIB1 文件标记无效");
    size_t pos = 4;
    const uint32_t version = pod_read<uint32_t>(head.data(), 16, pos);
    if (version != 5) {
        if (!version || version > 4) throw std::invalid_argument("ZIB1 版本不支持");
        const auto full = read(0, length);
        if (full.size() != length) throw std::invalid_argument("ZIB1 旧档截断");
        return deserialize_zib1(full.data(), length, [&](const auto& p){ if (check) check(p, version); });
    }
    const size_t n = pod_read<uint32_t>(head.data(), 16, pos);
    const uint32_t crc = pod_read<uint32_t>(head.data(), 16, pos);
    if (n > length - 16 || n > zib_payload_limit) throw std::invalid_argument("ZIB1 索引长度无效");
    const auto packed = read(16, n);
    if (packed.size() != n || compute_crc32(packed.data(), n) != crc)
        throw std::invalid_argument("ZIB1 索引校验失败");
    auto index = lzss_decompress(packed.data(), n, true);
    if (index.size() < 4) throw std::invalid_argument("ZIB1 缺少目录");
    pos = index.size() - 4;
    const size_t count = pod_read<uint32_t>(index.data(), index.size(), pos);
    if (!count || count > 131072 || count > (index.size() - 4) / 8)
        throw std::invalid_argument("ZIB1 目录越界");
    const size_t end = index.size() - 4 - 8 * count;
    pos = end;
    size_t offset = 16 + n;
    auto storage = std::make_shared<IslandBodyPages>(count, offset, std::move(read));
    for (auto& page : storage->directory) {
        page.offset = offset;
        page.length = pod_read<uint32_t>(index.data(), index.size(), pos);
        page.crc = pod_read<uint32_t>(index.data(), index.size(), pos);
        if (page.length < 4 || page.length > length - offset || page.length > (32u << 20))
            throw std::invalid_argument("ZIB1 局部页越界");
        offset += page.length;
    }
    if (offset != length) throw std::invalid_argument("ZIB1 归档长度不符");
    index.resize(end);
    if (check) check(index, version);
    return decode_records(index, version, std::move(storage));
}
