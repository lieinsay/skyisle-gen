#include "skyisle/island/hydro_input.hpp"
#include "archive_crc.hpp"

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace skyisle::island {
namespace {
void check(bool ok,const char* message) {
    if (!ok) throw std::invalid_argument(std::string("ZHY1: ")+message);
}

const uint8_t* bytes(std::string_view s) { return reinterpret_cast<const uint8_t*>(s.data()); }

// SHA-256 of the actual archive bytes, including ZIB pages and ZWW header.
std::string sha256(std::string_view s) {
    constexpr uint32_t K[]={
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
    };
    std::array<uint32_t,8> hash={0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
                                 0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    auto rotr=[](uint32_t x,int n) {return (x>>n)|(x<<(32-n));};
    const size_t padded=(s.size()+72)/64*64;
    for (size_t offset=0; offset<padded; offset+=64) {
        uint32_t w[64]{};
        for (int i=0; i<64; ++i) {
            const size_t k=offset+i;
            const uint8_t b=k<s.size() ? bytes(s)[k] : k==s.size() ? 0x80 :
                k<padded-8 ? 0 : uint8_t((uint64_t(s.size())*8)>>(8*(padded-1-k)));
            w[i/4]=(w[i/4]<<8)|b;
        }
        auto [a,b,c,d,e,f,g,h]=hash;
        for (int i=0; i<64; ++i) {
            if (i>=16) {
                const auto x=w[i-15],y=w[i-2];
                w[i]=w[i-16]+(rotr(x,7)^rotr(x,18)^(x>>3))+w[i-7]+(rotr(y,17)^rotr(y,19)^(y>>10));
            }
            const auto t=h+(rotr(e,6)^rotr(e,11)^rotr(e,25))+((e&f)^(~e&g))+K[i]+w[i];
            const auto u=(rotr(a,2)^rotr(a,13)^rotr(a,22))+((a&b)^(a&c)^(b&c));
            h=g; g=f; f=e; e=d+t; d=c; c=b; b=a; a=t+u;
        }
        hash[0]+=a; hash[1]+=b; hash[2]+=c; hash[3]+=d;
        hash[4]+=e; hash[5]+=f; hash[6]+=g; hash[7]+=h;
    }
    std::string hex;
    for (auto x:hash) for (int j=28; j>=0; j-=4) hex+="0123456789abcdef"[(x>>j)&15];
    return hex;
}

// Little endian scalar fields, no compiler padding. A common walk makes
// section order and required field widths identical on encode/decode.
struct Writer {
    std::vector<uint8_t> data;
    template<class T> void scalar(T x) { field(x,"invalid grid field"); }
    void text(std::string_view s) { data.insert(data.end(),s.begin(),s.end()); }
    template<class T> void field(T x,const char* label) {
        if constexpr (std::is_floating_point_v<T>) check(std::isfinite(x),label);
        const auto* p=reinterpret_cast<const uint8_t*>(&x);
        data.insert(data.end(),p,p+sizeof(x));
    }
    template<class T> void fixed(T x,const char* label) { field(x,label); }
};

struct Reader {
    std::string_view rest;
    template<class T> void scalar(T& x) { x=get<T>(); }
    std::string_view take(size_t n) {
        check(n<=rest.size(),"truncated record");
        auto part=rest.substr(0,n);
        rest.remove_prefix(n);
        return part;
    }
    void text(std::string_view expected) { check(take(expected.size())==expected,"missing section or wrong magic"); }
    template<class T> T get() {
        T value;
        std::memcpy(&value,take(sizeof(T)).data(),sizeof(T));
        return value;
    }
    template<class T> void fixed(T x,const char* label) { check(get<T>()==x,label); }
    template<class T> void field(T& x,const char* label) {
        const T value=get<T>();
        if constexpr (std::is_floating_point_v<T>) check(std::isfinite(value),label);
        check(value==x,label);
        x=value;
    }
    void finish() { check(rest.empty(),"unexpected trailing bytes"); }
};

void endian_check() {
    const uint16_t marker=1;
    check(*reinterpret_cast<const uint8_t*>(&marker)==1,"little endian host required");
}

LocalWaterForcing forcing(std::string_view file,const HydroIdentity& id,const WeatherInflate& inflate) {
    Reader header{file};
    const auto magic=header.take(4);
    check(magic=="ZWW1" || magic=="ZWW2","unknown weather format");
    header.fixed(id.node,"weather node mismatch");
    check(header.take(40)==id.island_sha1,"weather island_sha1 mismatch");
    const auto size=header.get<uint32_t>();
    check(size>0 && size<=128u*1024*1024 && !header.rest.empty(),"invalid weather length");
    auto payload=inflate(bytes(header.rest),header.rest.size(),size);
    check(payload.size()==size,"invalid inflated weather length");
    Reader r{std::string_view(reinterpret_cast<const char*>(payload.data()),size)};
    auto number=[&] {
        const double x=r.get<double>();
        check(std::isfinite(x),"non-finite weather field");
        return x;
    };
    auto series=[&](bool rain) {
        const uint32_t n=r.get<uint32_t>();
        check(n && n<=r.rest.size()/sizeof(double),"missing weather series");
        std::vector<double> v(n);
        for (auto& x:v) {
            x=number();
            check(!rain || x>=0.,"negative precipitation");
        }
        return v;
    };
    LocalWaterForcing w;
    w.day_seconds=number();
    w.climate_rain_mm=number();
    w.reference_height_m=number();
    w.lapse_c_km=number();
    w.rain_mm=series(true);
    w.temp_c=series(false);
    w.reference_temp_c=series(false);
    if (magic=="ZWW2") {
        w.antecedent_rain_mm=series(true);
        w.antecedent_temp_c=series(false);
        w.validate_antecedent();
    }
    r.finish();
    check(w.day_seconds==HydroInput::day_seconds && w.climate_rain_mm>0. &&
          w.reference_temp_c.size()==HydroInput::year_days && w.rain_mm.size()%HydroInput::year_days==0 &&
          w.temp_c.size()==w.rain_mm.size(),"invalid weather calendar");
    return w;
}

} // namespace

struct HydroCodec {
    template<class IO,class H>
    static void records(IO& io,H& h,int lakes) {
        auto& p=h.params_;
        io.text("PARM");
        io.field(p.fast_days,"invalid fast recession");
        io.field(p.slow_days,"invalid slow recession");
        io.field(p.bfi,"invalid baseflow fraction");
        io.field(p.snow_c,"invalid snow threshold");
        io.field(p.melt_mm_c_day,"invalid melt factor");
        io.field(p.lake_loss_m_day,"invalid lake loss");
        io.field(p.mean_runoff_mm,"invalid mean runoff");
        io.field(p.mean_rain_mm,"invalid mean precipitation");
        for (auto& x:p.ksat_m_day) io.field(x,"invalid substrate conductivity");
        io.text("DAYS");
        io.fixed(uint32_t(h.days_.size()),"day count mismatch");
        for (auto& d:h.days_) {
            io.field(d.rain_mm,"invalid rain_mm");
            io.field(d.temp_c,"invalid temperature");
            for (auto& rate:d.rate) io.field(rate,"invalid rainfall profile");
        }
        io.text("GRID");
        auto& g=h.grid_;
        io.field(g.rows,"invalid rows");
        io.field(g.cols,"invalid columns");
        io.field(g.x0_m,"invalid grid origin");
        io.field(g.z0_m,"invalid grid origin");
        io.field(g.spacing_m,"invalid grid spacing");
        io.field(h.reaches_,"invalid reach count");
        io.fixed(int32_t(lakes),"invalid lake count");
        if constexpr (std::is_same_v<IO,Reader>) {
            const auto count=io.template get<uint32_t>();
            check(count && count<=uint32_t(g.rows*g.cols) && count<=io.rest.size()/30,"invalid land count");
            h.cells_.resize(count);
        } else io.fixed(uint32_t(h.cells_.size()),"land count");
        uint32_t next=0;
        for (auto& c:h.cells_) {
            io.scalar(c.grid);
            io.scalar(c.owner);
            io.scalar(c.station);
            io.scalar(c.area_m2);
            io.scalar(c.elevation_m);
            io.scalar(c.slope_deg);
            io.scalar(c.runoff_ratio);
            io.scalar(c.material);
            io.scalar(c.lake_surface);
            check(c.grid>=next && c.grid<uint32_t(g.rows*g.cols),"duplicate or invalid land cell");
            next=c.grid+1;
            check(c.owner>=0 && c.owner<=h.reaches_+lakes,"invalid catchment ID");
            check(c.area_m2>0. && std::isfinite(c.area_m2),"invalid cell area");
            check(std::isfinite(c.elevation_m) && c.slope_deg>=0. && c.slope_deg<=90.,"invalid terrain");
            check(c.runoff_ratio>0. && c.runoff_ratio<=1. && c.material>SUB_AIR &&
                  c.material<SUB_MAT_COUNT && c.lake_surface<=1,"invalid cell properties");
        }
        io.text("LINK");
        io.fixed(uint32_t(h.transfers_.size()),"missing transfers");
        for (auto& t:h.transfers_) {
            io.field(t.from,"broken transfer source");
            io.field(t.from_station,"broken transfer station");
            io.field(t.to,"broken transfer receiver");
            io.field(t.to_station,"broken receiving station");
            io.field(t.cavity,"broken cavity pair");
            io.field(t.x0,"invalid inlet");
            io.field(t.z0,"invalid inlet");
            io.field(t.x1,"invalid outlet");
            io.field(t.z1,"invalid outlet");
            io.field(t.fraction,"invalid fraction");
        }
        io.text("INIT");
    }

    template<class IO,class Moment>
    static void initial(IO& io,Moment& m) {
        io.field(m.stores.snow_mm,"invalid initial snow");
        io.field(m.stores.fast_mm,"invalid initial fast storage");
        io.field(m.stores.slow_mm,"invalid initial slow storage");
        for (size_t l=0; l<m.lake_volume_m3.size(); ++l) {
            io.field(m.lake_volume_m3[l],"invalid lake storage");
            io.field(m.lake_stage_m[l],"invalid lake stage");
            io.field(m.lake_outflow_m3s[l],"invalid lake outflow");
        }
        for (auto& v:m.transfer_m3s) io.field(v,"invalid initial transfer");
    }
};

HydroSource::HydroSource(HydroIdentity expected,std::string_view zib,std::string_view file,
                         const WeatherInflate& inflate) : id(std::move(expected)) {
    endian_check();
    check(id.node>=0 && id.island>=0 && id.island_sha1.size()==40 &&
          id.island_sha1.find_first_not_of("0123456789abcdef")==std::string::npos,"invalid identity");
    Reader r{zib};
    r.text("ZIB1");
    r.fixed(uint32_t(5),"expected ZIB1 v5");
    weather=forcing(file,id,inflate);
    check(id.start_day>=0 && size_t(id.start_day)<weather.rain_mm.size() && id.start_seconds>=0. &&
          id.start_seconds<weather.day_seconds,"invalid starting instant");
    body=IslandBody3D::deserialize_zib1(bytes(zib),zib.size());
    check(body.seed==id.seed && body.node_id==id.node && body.island_id==id.island,"terrain identity mismatch");
    check(std::isfinite(body.spacing_m) && body.spacing_m>0. && body.mean_rain_mm>0. && body.mean_runoff_mm>0.,
          "invalid terrain parameters");
    zib_sha256=sha256(zib);
    weather_sha256=sha256(file);
}

std::vector<uint8_t> HydroInput::encode() const {
    Writer w;
    w.text("ZHY1");
    w.fixed(version,"version");
    w.fixed(uint32_t(0),"length");
    w.fixed(uint32_t(0),"crc");
    w.fixed(id_.seed,"seed");
    w.fixed(id_.node,"node");
    w.fixed(id_.island,"island");
    w.text(zib_sha256_);
    w.text(id_.island_sha1);
    w.text(weather_sha256_);
    w.fixed(day_seconds,"day_seconds");
    w.fixed(int32_t(year_days),"year_days");
    w.fixed(uint32_t(days_.size()),"day count");
    w.fixed(id_.start_day,"start day");
    w.fixed(id_.start_seconds,"start seconds");
    HydroCodec::records(w,*this,lakes());
    HydroCodec::initial(w,initial_);
    check(w.data.size()-16<=UINT32_MAX,"payload too large");
    const uint32_t n=uint32_t(w.data.size()-16), crc=compute_crc32(w.data.data()+16,n);
    std::memcpy(w.data.data()+8,&n,4);
    std::memcpy(w.data.data()+12,&crc,4);
    return std::move(w.data);
}

HydroInput HydroInput::decode(std::string_view archive,const HydroSource& source) {
    Reader r{archive};
    r.text("ZHY1");
    r.fixed(version,"unsupported format version");
    const auto n=r.get<uint32_t>(), crc=r.get<uint32_t>();
    check(n==r.rest.size(),"payload length mismatch");
    check(compute_crc32(bytes(r.rest),n)==crc,"CRC32 mismatch");
    const auto& id=source.id;
    r.fixed(id.seed,"wrong seed");
    r.fixed(id.node,"wrong node");
    r.fixed(id.island,"wrong island");
    check(r.take(64)==source.zib_sha256,"terrain SHA-256 mismatch");
    check(r.take(40)==id.island_sha1,"island_sha1 mismatch");
    check(r.take(64)==source.weather_sha256,"weather SHA-256 mismatch");
    r.fixed(day_seconds,"invalid day_seconds");
    r.fixed(int32_t(year_days),"invalid year_days");
    r.fixed(uint32_t(source.weather.rain_mm.size()),"weather length mismatch");
    r.fixed(id.start_day,"incorrect start day");
    r.fixed(id.start_seconds,"incorrect start seconds");

    // Strict source verification: the independent projection also catches
    // plausible positive replacements with a freshly recomputed CRC.
    auto h=layout(source);
    HydroCodec::records(r,h,int(source.body.lakes.size()));
    h.verify_cells(source.body);
    h.index(source);
    h.initial_=h.moment(id.start_day,id.start_seconds);
    HydroCodec::initial(r,h.initial_);
    r.finish();
    return h;
}
} // namespace skyisle::island
