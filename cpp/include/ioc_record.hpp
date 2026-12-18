#pragma once
#include <string>
#include <cstdint>

// One raw IOC submission row, as read from the ingestion CSV
// (ioc_id,indicator,type,feed,first_seen,age_days,label).
struct RawRecord {
    std::string ioc_id;
    std::string indicator;
    std::string type;
    std::string feed;
    long long   first_seen_epoch; // seconds since epoch, parsed from "YYYY-MM-DD HH:MM:SS"
    double      age_days;
    std::string label;
};

constexpr int TIME_BUCKET_MINUTES = 30; // must match the old Python TIME_BUCKET_MINUTES

inline long long time_bucket(long long epoch_seconds, int bucket_minutes = TIME_BUCKET_MINUTES) {
    long long epoch_minutes = epoch_seconds / 60;
    return epoch_minutes / bucket_minutes;
}
