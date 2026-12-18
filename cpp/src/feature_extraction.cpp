#include "feature_extraction.hpp"
#include <unordered_map>
#include <map>
#include <algorithm>
#include <cmath>
#include <numeric>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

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

// Pass 1 (sequential, O(n), shared by every worker/thread):
// per-(time_bucket, feed) submission counts, then per-bucket mean/std
// of those counts across feeds -- the population-level volume baseline.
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
    for (const auto& [key, count] : bucket_feed_counts) {
        bucket_volumes[key.bucket].push_back(static_cast<double>(count));
    }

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

// Group raw records by ioc_id, preserving first-seen order of each ioc_id's
// first appearance in the input (so output order is stable/deterministic).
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

// The Map step: compute the five engineered features for one IOC's records.
// Identical logic in the sequential and OpenMP paths.
FeatureRow compute_feature_row(
    const std::string& ioc_id,
    const std::vector<const RawRecord*>& records,
    const std::unordered_map<BucketKey, int, BucketKeyHash>& bucket_feed_counts,
    const std::unordered_map<long long, BucketStats>& bucket_stats)
{
    // (a) cross-feed agreement count
    std::map<std::string, bool> feeds_seen;
    for (auto* r : records) feeds_seen[r->feed] = true;
    int n_feeds = static_cast<int>(feeds_seen.size());

    // (b) submission velocity: re-submissions per hour from the same feed
    std::vector<const RawRecord*> sorted_records = records;
    std::sort(sorted_records.begin(), sorted_records.end(),
              [](const RawRecord* a, const RawRecord* b) { return a->first_seen_epoch < b->first_seen_epoch; });

    double velocity = 0.0;
    if (sorted_records.size() > 1) {
        double span_hours = (sorted_records.back()->first_seen_epoch - sorted_records.front()->first_seen_epoch) / 3600.0;
        span_hours = std::max(span_hours, 1.0 / 60.0);
        velocity = static_cast<double>(sorted_records.size()) / span_hours;
    }

    // (c) indicator age in days, (d) WHOIS-style proxy (reuses age_days)
    double age_days = records[0]->age_days;
    double whois_age_days = age_days;

    // (e) population-level volume z-score
    double zsum = 0.0;
    for (auto* r : records) {
        long long b = time_bucket(r->first_seen_epoch);
        const auto& stats = bucket_stats.at(b);
        int feed_count = bucket_feed_counts.at({b, r->feed});
        zsum += (feed_count - stats.mean) / stats.stddev;
    }
    double volume_zscore = zsum / static_cast<double>(records.size());

    return FeatureRow{
        ioc_id,
        records[0]->indicator,
        records[0]->type,
        n_feeds,
        velocity,
        age_days,
        whois_age_days,
        volume_zscore,
        records[0]->label
    };
}

} // namespace

std::vector<FeatureRow> extract_features_sequential(const std::vector<RawRecord>& records) {
    std::unordered_map<BucketKey, int, BucketKeyHash> bucket_feed_counts;
    std::unordered_map<long long, BucketStats> bucket_stats;
    build_shared_statistics(records, bucket_feed_counts, bucket_stats);

    auto groups = group_by_ioc(records);

    std::vector<FeatureRow> result;
    result.reserve(groups.size());
    for (const auto& [ioc_id, recs] : groups) {
        result.push_back(compute_feature_row(ioc_id, recs, bucket_feed_counts, bucket_stats));
    }
    return result;
}

std::vector<FeatureRow> extract_features_omp(const std::vector<RawRecord>& records, int n_threads) {
    std::unordered_map<BucketKey, int, BucketKeyHash> bucket_feed_counts;
    std::unordered_map<long long, BucketStats> bucket_stats;
    build_shared_statistics(records, bucket_feed_counts, bucket_stats); // cheap, kept sequential

    auto groups = group_by_ioc(records);
    int n = static_cast<int>(groups.size());
    std::vector<FeatureRow> result(n);

#ifdef _OPENMP
    omp_set_num_threads(n_threads);
#endif

    // Data-parallel Map step: each thread computes features for its slice
    // of IOCs, reading the shared read-only bucket statistics built above.
    #pragma omp parallel for schedule(static) default(none) \
        shared(groups, bucket_feed_counts, bucket_stats, result, n)
    for (int i = 0; i < n; ++i) {
        result[i] = compute_feature_row(groups[i].first, groups[i].second, bucket_feed_counts, bucket_stats);
    }

    return result;
}
