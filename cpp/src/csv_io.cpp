#include "csv_io.hpp"
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <ctime>
#include <cstring>

static std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> fields;
    std::string cur;
    for (char c : line) {
        if (c == ',') {
            fields.push_back(cur);
            cur.clear();
        } else if (c != '\r') {
            cur.push_back(c);
        }
    }
    fields.push_back(cur);
    return fields;
}

static long long parse_timestamp(const std::string& s) {
    // Expected format: "YYYY-MM-DD HH:MM:SS" (fractional seconds, if present, are ignored).
    std::tm tm{};
    std::string clean = s.substr(0, s.find('.'));
    if (sscanf(clean.c_str(), "%d-%d-%d %d:%d:%d",
               &tm.tm_year, &tm.tm_mon, &tm.tm_mday,
               &tm.tm_hour, &tm.tm_min, &tm.tm_sec) != 6) {
        throw std::runtime_error("Could not parse timestamp: " + s);
    }
    tm.tm_year -= 1900;
    tm.tm_mon  -= 1;
    return static_cast<long long>(timegm(&tm));
}

std::vector<RawRecord> read_raw_csv(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Could not open input CSV: " + path);

    std::string header;
    std::getline(in, header);
    // Expected header: ioc_id,indicator,type,feed,first_seen,age_days,label

    std::vector<RawRecord> records;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto f = split_csv_line(line);
        if (f.size() < 7) continue;
        RawRecord r;
        r.ioc_id            = f[0];
        r.indicator         = f[1];
        r.type              = f[2];
        r.feed              = f[3];
        r.first_seen_epoch  = parse_timestamp(f[4]);
        r.age_days          = std::stod(f[5]);
        r.label             = f[6];
        records.push_back(std::move(r));
    }
    return records;
}

void write_feature_csv(const std::string& path, const std::vector<FeatureRow>& rows) {
    std::ofstream out(path);
    out << "ioc_id,indicator,type,n_feeds,velocity,age_days,whois_age_days,volume_zscore,label\n";
    for (const auto& r : rows) {
        out << r.ioc_id << ',' << r.indicator << ',' << r.type << ','
            << r.n_feeds << ',' << r.velocity << ',' << r.age_days << ','
            << r.whois_age_days << ',' << r.volume_zscore << ',' << r.label << '\n';
    }
}

std::vector<FeatureRow> read_feature_csv(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Could not open feature CSV: " + path);
    std::string header;
    std::getline(in, header);
    std::vector<FeatureRow> rows;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto f = split_csv_line(line);
        if (f.size() < 9) continue;
        FeatureRow r;
        r.ioc_id         = f[0];
        r.indicator      = f[1];
        r.type           = f[2];
        r.n_feeds        = std::stoi(f[3]);
        r.velocity       = std::stod(f[4]);
        r.age_days       = std::stod(f[5]);
        r.whois_age_days = std::stod(f[6]);
        r.volume_zscore  = std::stod(f[7]);
        r.label          = f[8];
        rows.push_back(std::move(r));
    }
    return rows;
}

void write_scored_csv(const std::string& path, const std::vector<ScoredRow>& rows) {
    std::ofstream out(path);
    out << "ioc_id,indicator,type,n_feeds,velocity,age_days,whois_age_days,volume_zscore,"
           "label,iso_forest_score,autoencoder_score,trust_score,verdict\n";
    for (const auto& r : rows) {
        const auto& f = r.features;
        out << f.ioc_id << ',' << f.indicator << ',' << f.type << ','
            << f.n_feeds << ',' << f.velocity << ',' << f.age_days << ','
            << f.whois_age_days << ',' << f.volume_zscore << ',' << f.label << ','
            << r.iso_forest_score << ',' << r.autoencoder_score << ','
            << r.trust_score << ',' << r.verdict << '\n';
    }
}
