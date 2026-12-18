#include "feature_extraction_mpi.hpp"
#include <mpi.h>
#include <cstring>
#include <unordered_map>
#include <map>
#include <algorithm>
#include <cmath>
#include <numeric>

namespace {

// Fixed-size POD mirror of RawRecord/FeatureRow, so it can be MPI_Bcast /
// MPI_Gatherv'd as raw bytes without a custom MPI datatype or serializer.
struct FlatRecord {
    char ioc_id[32];
    char indicator[128];
    char type[16];
    char feed[32];
    long long first_seen_epoch;
    double age_days;
    char label[48];
};

struct FlatFeature {
    char ioc_id[32];
    char indicator[128];
    char type[16];
    int n_feeds;
    double velocity;
    double age_days;
    double whois_age_days;
    double volume_zscore;
    char label[48];
};

void copy_str(char* dst, size_t dst_size, const std::string& src) {
    std::strncpy(dst, src.c_str(), dst_size - 1);
    dst[dst_size - 1] = '\0';
}

FlatRecord to_flat(const RawRecord& r) {
    FlatRecord f{};
    copy_str(f.ioc_id, sizeof(f.ioc_id), r.ioc_id);
    copy_str(f.indicator, sizeof(f.indicator), r.indicator);
    copy_str(f.type, sizeof(f.type), r.type);
    copy_str(f.feed, sizeof(f.feed), r.feed);
    f.first_seen_epoch = r.first_seen_epoch;
    f.age_days = r.age_days;
    copy_str(f.label, sizeof(f.label), r.label);
    return f;
}

RawRecord from_flat(const FlatRecord& f) {
    RawRecord r;
    r.ioc_id = f.ioc_id;
    r.indicator = f.indicator;
    r.type = f.type;
    r.feed = f.feed;
    r.first_seen_epoch = f.first_seen_epoch;
    r.age_days = f.age_days;
    r.label = f.label;
    return r;
}

FlatFeature to_flat(const FeatureRow& r) {
    FlatFeature f{};
    copy_str(f.ioc_id, sizeof(f.ioc_id), r.ioc_id);
    copy_str(f.indicator, sizeof(f.indicator), r.indicator);
    copy_str(f.type, sizeof(f.type), r.type);
    f.n_feeds = r.n_feeds;
    f.velocity = r.velocity;
    f.age_days = r.age_days;
    f.whois_age_days = r.whois_age_days;
    f.volume_zscore = r.volume_zscore;
    copy_str(f.label, sizeof(f.label), r.label);
    return f;
}

FeatureRow from_flat(const FlatFeature& f) {
    return FeatureRow{f.ioc_id, f.indicator, f.type, f.n_feeds, f.velocity,
                       f.age_days, f.whois_age_days, f.volume_zscore, f.label};
}

struct BucketKey {
    long long bucket;
    std::string feed;
    bool operator==(const BucketKey& o) const { return bucket == o.bucket && feed == o.feed; }
};
struct BucketKeyHash {
    size_t operator()(const BucketKey& k) const {
        return std::hash<long long>()(k.bucket) ^ (std::hash<std::string>()(k.feed) << 1);
    }
};
struct BucketStats { double mean; double stddev; };

void build_shared_statistics(
    const std::vector<RawRecord>& records,
    std::unordered_map<BucketKey, int, BucketKeyHash>& bucket_feed_counts,
    std::unordered_map<long long, BucketStats>& bucket_stats)
{
    for (const auto& r : records) {
        long long b = time_bucket(r.first_seen_epoch);
        bucket_feed_counts[{b, r.feed}]++;
    }
    std::unordered_map<long long, std::vector<double>> bucket_volumes;
    for (const auto& [key, count] : bucket_feed_counts)
        bucket_volumes[key.bucket].push_back(static_cast<double>(count));
    for (const auto& [bucket, counts] : bucket_volumes) {
        double mean = std::accumulate(counts.begin(), counts.end(), 0.0) / counts.size();
        double var = 0.0;
        for (double c : counts) var += (c - mean) * (c - mean);
        var /= counts.size();
        double stddev = std::sqrt(var);
        if (stddev <= 1e-6) stddev = 1.0;
        bucket_stats[bucket] = {mean, stddev};
    }
}

std::vector<std::pair<std::string, std::vector<const RawRecord*>>> group_by_ioc(
    const std::vector<RawRecord>& records)
{
    std::unordered_map<std::string, int> index_of;
    std::vector<std::pair<std::string, std::vector<const RawRecord*>>> groups;
    for (const auto& r : records) {
        auto it = index_of.find(r.ioc_id);
        if (it == index_of.end()) {
            index_of[r.ioc_id] = static_cast<int>(groups.size());
            groups.push_back({r.ioc_id, {&r}});
        } else {
            groups[it->second].second.push_back(&r);
        }
    }
    return groups;
}

FeatureRow compute_feature_row(
    const std::string& ioc_id,
    const std::vector<const RawRecord*>& records,
    const std::unordered_map<BucketKey, int, BucketKeyHash>& bucket_feed_counts,
    const std::unordered_map<long long, BucketStats>& bucket_stats)
{
    std::map<std::string, bool> feeds_seen;
    for (auto* r : records) feeds_seen[r->feed] = true;
    int n_feeds = static_cast<int>(feeds_seen.size());

    std::vector<const RawRecord*> sorted_records = records;
    std::sort(sorted_records.begin(), sorted_records.end(),
              [](const RawRecord* a, const RawRecord* b) { return a->first_seen_epoch < b->first_seen_epoch; });

    double velocity = 0.0;
    if (sorted_records.size() > 1) {
        double span_hours = (sorted_records.back()->first_seen_epoch - sorted_records.front()->first_seen_epoch) / 3600.0;
        span_hours = std::max(span_hours, 1.0 / 60.0);
        velocity = static_cast<double>(sorted_records.size()) / span_hours;
    }

    double age_days = records[0]->age_days;
    double whois_age_days = age_days;

    double zsum = 0.0;
    for (auto* r : records) {
        long long b = time_bucket(r->first_seen_epoch);
        const auto& stats = bucket_stats.at(b);
        int feed_count = bucket_feed_counts.at({b, r->feed});
        zsum += (feed_count - stats.mean) / stats.stddev;
    }
    double volume_zscore = zsum / static_cast<double>(records.size());

    return FeatureRow{ioc_id, records[0]->indicator, records[0]->type, n_feeds,
                       velocity, age_days, whois_age_days, volume_zscore, records[0]->label};
}

} // namespace

std::vector<FeatureRow> extract_features_mpi(const std::vector<RawRecord>& records_on_rank0,
                                              int rank, int world_size) {
    // Step 1: broadcast the full raw record set to every rank. Each rank then
    // redundantly (but cheaply, O(n)) rebuilds the same bucket statistics
    // locally -- this trades a few bytes of recomputation for not needing a
    // custom MPI datatype to broadcast a std::unordered_map.
    int n_records = (rank == 0) ? static_cast<int>(records_on_rank0.size()) : 0;
    MPI_Bcast(&n_records, 1, MPI_INT, 0, MPI_COMM_WORLD);

    std::vector<FlatRecord> flat_records(n_records);
    if (rank == 0) {
        for (int i = 0; i < n_records; ++i) flat_records[i] = to_flat(records_on_rank0[i]);
    }
    MPI_Bcast(flat_records.data(), n_records * static_cast<int>(sizeof(FlatRecord)), MPI_BYTE, 0, MPI_COMM_WORLD);

    std::vector<RawRecord> records(n_records);
    for (int i = 0; i < n_records; ++i) records[i] = from_flat(flat_records[i]);

    std::unordered_map<BucketKey, int, BucketKeyHash> bucket_feed_counts;
    std::unordered_map<long long, BucketStats> bucket_stats;
    build_shared_statistics(records, bucket_feed_counts, bucket_stats);

    // Step 2: every rank independently groups by IOC (deterministic order,
    // identical on all ranks since 'records' is identical everywhere), then
    // takes only its own contiguous slice -- equivalent to a scatter of the
    // IOC list without needing variable-length Scatterv of nested records.
    auto groups = group_by_ioc(records);
    int n_iocs = static_cast<int>(groups.size());

    int base = n_iocs / world_size;
    int rem = n_iocs % world_size;
    int my_start = rank * base + std::min(rank, rem);
    int my_count = base + (rank < rem ? 1 : 0);

    std::vector<FlatFeature> my_results(my_count);
    for (int i = 0; i < my_count; ++i) {
        int idx = my_start + i;
        my_results[i] = to_flat(compute_feature_row(groups[idx].first, groups[idx].second,
                                                      bucket_feed_counts, bucket_stats));
    }

    // Step 3: gather every rank's chunk back to rank 0 (the Reduce/join step).
    std::vector<int> counts(world_size), displs(world_size);
    if (rank == 0) {
        for (int r = 0; r < world_size; ++r) {
            int b = n_iocs / world_size, rm = n_iocs % world_size;
            counts[r] = (b + (r < rm ? 1 : 0)) * static_cast<int>(sizeof(FlatFeature));
        }
        displs[0] = 0;
        for (int r = 1; r < world_size; ++r) displs[r] = displs[r - 1] + counts[r - 1];
    }

    std::vector<FlatFeature> all_results;
    if (rank == 0) all_results.resize(n_iocs);

    MPI_Gatherv(my_results.data(), my_count * static_cast<int>(sizeof(FlatFeature)), MPI_BYTE,
                rank == 0 ? all_results.data() : nullptr,
                rank == 0 ? counts.data() : nullptr,
                rank == 0 ? displs.data() : nullptr,
                MPI_BYTE, 0, MPI_COMM_WORLD);

    std::vector<FeatureRow> result;
    if (rank == 0) {
        result.reserve(n_iocs);
        for (const auto& f : all_results) result.push_back(from_flat(f));
    }
    return result;
}
