// Reading STL and OBJ meshes, and writing VTK PolyData.
#include <algorithm>
#include <bit>
#include <cctype>
#include <charconv>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string_view>

#include "potflow/mesh.hpp"

#if !defined(POTFLOW_HAVE_FLOAT_FROM_CHARS)
#include <clocale>
#if defined(__APPLE__)
#include <xlocale.h>
#endif
#endif

// STL, and the VTK files written here, store little-endian binary data, as every supported host does.
static_assert(std::endian::native == std::endian::little, "potflow assumes a little-endian host");

namespace potflow {
namespace {

[[noreturn]] void fail(const std::filesystem::path& path, const std::string& why) {
    throw std::runtime_error(path.string() + ": " + why);
}

std::string read_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        fail(path, "cannot open file");
    }
    const auto size = static_cast<std::size_t>(in.tellg());
    std::string data(size, '\0');
    in.seekg(0);
    if (!in.read(data.data(), static_cast<std::streamsize>(size))) {
        fail(path, "cannot read file");
    }
    return data;
}

std::string lowercase(std::string s) {
    std::ranges::transform(s, s.begin(), [](unsigned char c) { return std::tolower(c); });
    return s;
}

// A forward-only tokenizer over a text buffer.
class Tokens {
public:
    explicit Tokens(std::string_view text) : text_(text) {}

    // Next whitespace-separated token on the current line, or empty at end of line.
    std::string_view next_in_line() {
        while (pos_ < text_.size() && (text_[pos_] == ' ' || text_[pos_] == '\t' ||
                                       text_[pos_] == '\r')) {
            ++pos_;
        }
        const std::size_t start = pos_;
        while (pos_ < text_.size() && !std::isspace(static_cast<unsigned char>(text_[pos_]))) {
            ++pos_;
        }
        return text_.substr(start, pos_ - start);
    }
    // Next token anywhere, or empty at end of input.
    std::string_view next() {
        while (pos_ < text_.size() && std::isspace(static_cast<unsigned char>(text_[pos_]))) {
            ++pos_;
        }
        return next_in_line();
    }
    void skip_line() {
        while (pos_ < text_.size() && text_[pos_] != '\n') {
            ++pos_;
        }
        if (pos_ < text_.size()) {
            ++pos_;
        }
    }
    [[nodiscard]] bool done() const { return pos_ >= text_.size(); }
    [[nodiscard]] std::size_t line_number() const {
        return 1 + static_cast<std::size_t>(std::count(text_.begin(), text_.begin() +
                                                       static_cast<std::ptrdiff_t>(pos_), '\n'));
    }

private:
    std::string_view text_;
    std::size_t pos_ = 0;
};

bool parse_double(std::string_view token, double& out) {
#if defined(POTFLOW_HAVE_FLOAT_FROM_CHARS)
    const auto* end = token.data() + token.size();
    auto [ptr, ec] = std::from_chars(token.data(), end, out);
    return ec == std::errc() && ptr == end;
#else
    // strtod in the "C" locale, whatever the process's, on a terminated copy of the token.
    static const locale_t c_locale = newlocale(LC_ALL_MASK, "C", nullptr);
    char text[64];
    if (token.empty() || token.size() >= sizeof text) {
        return false;
    }
    std::memcpy(text, token.data(), token.size());
    text[token.size()] = '\0';
    char* end = nullptr;
    errno = 0;
    out = strtod_l(text, &end, c_locale);
    return end == text + token.size() && errno != ERANGE;
#endif
}

TriMesh read_stl_binary(const std::string& data) {
    std::uint32_t count = 0;
    std::memcpy(&count, data.data() + 80, 4);
    TriMesh mesh;
    mesh.vertices.reserve(std::size_t{3} * count);
    mesh.faces.reserve(count);
    const char* p = data.data() + 84;
    for (std::uint32_t t = 0; t < count; ++t, p += 50) {
        float f[9];
        std::memcpy(f, p + 12, sizeof f);  // skip the stored normal: winding is authoritative
        const auto base = static_cast<std::uint32_t>(mesh.vertices.size());
        for (int v = 0; v < 3; ++v) {
            mesh.vertices.push_back({f[3 * v], f[3 * v + 1], f[3 * v + 2]});
        }
        mesh.faces.push_back({base, base + 1, base + 2});
    }
    return mesh;
}

TriMesh read_stl_ascii(const std::string& data, const std::filesystem::path& path) {
    TriMesh mesh;
    Tokens tok(data);
    std::array<Vec3d, 3> tri;
    int corner = 0;
    while (!tok.done()) {
        const std::string_view word = tok.next();
        if (word == "vertex") {
            Vec3d v;
            for (int k = 0; k < 3; ++k) {
                if (!parse_double(tok.next(), v[k])) {
                    fail(path, "bad vertex coordinate near line " +
                                   std::to_string(tok.line_number()));
                }
            }
            if (corner < 3) {
                tri[static_cast<std::size_t>(corner)] = v;
            }
            ++corner;
        } else if (word == "endfacet") {
            if (corner != 3) {
                fail(path, "facet without exactly 3 vertices near line " +
                               std::to_string(tok.line_number()));
            }
            const auto base = static_cast<std::uint32_t>(mesh.vertices.size());
            mesh.vertices.insert(mesh.vertices.end(), tri.begin(), tri.end());
            mesh.faces.push_back({base, base + 1, base + 2});
            corner = 0;
        }
    }
    return mesh;
}

}  // namespace

TriMesh read_stl(const std::filesystem::path& path) {
    const std::string data = read_file(path);
    if (data.size() >= 84) {
        std::uint32_t count = 0;
        std::memcpy(&count, data.data() + 80, 4);
        // The size test is decisive: many binary files also begin with "solid".
        if (data.size() == 84 + std::size_t{50} * count) {
            return read_stl_binary(data);
        }
    }
    if (data.compare(0, 5, "solid") == 0) {
        return read_stl_ascii(data, path);
    }
    fail(path, "not a binary or ASCII STL file");
}

TriMesh read_obj(const std::filesystem::path& path) {
    const std::string data = read_file(path);
    TriMesh mesh;
    Tokens tok(data);
    std::vector<std::uint32_t> poly;
    while (!tok.done()) {
        const std::string_view word = tok.next_in_line();
        if (word == "v") {
            Vec3d v;
            for (int k = 0; k < 3; ++k) {
                if (!parse_double(tok.next_in_line(), v[k])) {
                    fail(path, "bad vertex near line " + std::to_string(tok.line_number()));
                }
            }
            mesh.vertices.push_back(v);
        } else if (word == "f") {
            poly.clear();
            for (std::string_view t = tok.next_in_line(); !t.empty(); t = tok.next_in_line()) {
                // "i", "i/t", "i//n" or "i/t/n": only the position index matters.
                const std::string_view idx = t.substr(0, t.find('/'));
                long long i = 0;
                auto [ptr, ec] = std::from_chars(idx.data(), idx.data() + idx.size(), i);
                if (ec != std::errc() || i == 0) {
                    fail(path, "bad face index near line " + std::to_string(tok.line_number()));
                }
                const auto n = static_cast<long long>(mesh.vertices.size());
                const long long zero_based = i > 0 ? i - 1 : n + i;  // negative: from the end
                if (zero_based < 0 || zero_based >= n) {
                    fail(path, "face index out of range near line " +
                                   std::to_string(tok.line_number()));
                }
                poly.push_back(static_cast<std::uint32_t>(zero_based));
            }
            for (std::size_t k = 1; k + 1 < poly.size(); ++k) {
                mesh.faces.push_back({poly[0], poly[k], poly[k + 1]});
            }
        }
        tok.skip_line();
    }
    return mesh;
}

TriMesh read_mesh(const std::filesystem::path& path) {
    const std::string ext = lowercase(path.extension().string());
    if (ext == ".stl") {
        return read_stl(path);
    }
    if (ext == ".obj") {
        return read_obj(path);
    }
    fail(path, "unsupported mesh format '" + ext + "' (use .stl or .obj)");
}

namespace {

// Raw appended binary data for a VTK XML file: arrays are written after the XML, each prefixed by
// its byte count, and referenced from the XML by offset.
class Appended {
public:
    // Registers an array and returns its offset.
    template <class T>
    std::uint64_t add(std::span<const T> values) {
        const std::uint64_t offset = bytes_.size();
        const std::uint64_t n = values.size_bytes();
        const auto* np = reinterpret_cast<const char*>(&n);
        bytes_.insert(bytes_.end(), np, np + sizeof n);
        const auto* vp = reinterpret_cast<const char*>(values.data());
        bytes_.insert(bytes_.end(), vp, vp + n);
        return offset;
    }
    [[nodiscard]] const std::vector<char>& bytes() const { return bytes_; }

private:
    std::vector<char> bytes_;
};

}  // namespace

void write_vtp(const std::filesystem::path& path, const TriMesh& mesh,
               std::span<const Field> cell_fields, std::span<const Field> point_fields) {
    Appended blob;
    std::string xml;
    xml += "<?xml version=\"1.0\"?>\n<VTKFile type=\"PolyData\" version=\"1.0\" "
           "byte_order=\"LittleEndian\" header_type=\"UInt64\">\n<PolyData>\n";
    xml += "<Piece NumberOfPoints=\"" + std::to_string(mesh.num_vertices()) +
           "\" NumberOfPolys=\"" + std::to_string(mesh.num_faces()) + "\">\n";

    auto data_array = [&](const char* type, const std::string& name, int components,
                          std::uint64_t offset) {
        xml += "<DataArray type=\"";
        xml += type;
        xml += "\" Name=\"" + name + "\" NumberOfComponents=\"" + std::to_string(components) +
               "\" format=\"appended\" offset=\"" + std::to_string(offset) + "\"/>\n";
    };
    auto fields = [&](const char* tag, std::span<const Field> list, std::size_t count) {
        xml += std::string("<") + tag + ">\n";
        for (const Field& f : list) {
            if (f.values.size() != count * static_cast<std::size_t>(f.components)) {
                fail(path, "field '" + f.name + "' has the wrong number of values");
            }
            data_array("Float64", f.name, f.components, blob.add(f.values));
        }
        xml += std::string("</") + tag + ">\n";
    };

    fields("PointData", point_fields, mesh.num_vertices());
    fields("CellData", cell_fields, mesh.num_faces());

    xml += "<Points>\n";
    data_array("Float64", "Points", 3,
               blob.add(std::span<const double>(&mesh.vertices.data()->x,
                                                3 * mesh.num_vertices())));
    xml += "</Points>\n<Polys>\n";
    std::vector<std::int64_t> connectivity;
    std::vector<std::int64_t> offsets;
    connectivity.reserve(3 * mesh.num_faces());
    offsets.reserve(mesh.num_faces());
    for (const auto& f : mesh.faces) {
        connectivity.insert(connectivity.end(), f.begin(), f.end());
        offsets.push_back(static_cast<std::int64_t>(connectivity.size()));
    }
    data_array("Int64", "connectivity", 1, blob.add(std::span<const std::int64_t>(connectivity)));
    data_array("Int64", "offsets", 1, blob.add(std::span<const std::int64_t>(offsets)));
    xml += "</Polys>\n</Piece>\n</PolyData>\n<AppendedData encoding=\"raw\">\n_";

    std::ofstream out(path, std::ios::binary);
    if (!out) {
        fail(path, "cannot create file");
    }
    out.write(xml.data(), static_cast<std::streamsize>(xml.size()));
    out.write(blob.bytes().data(), static_cast<std::streamsize>(blob.bytes().size()));
    out << "\n</AppendedData>\n</VTKFile>\n";
    if (!out) {
        fail(path, "write failed");
    }
}

}  // namespace potflow
