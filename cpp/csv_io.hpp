#pragma once
#include <vector>
#include <string>
#include "ioc_record.hpp"

// Reads the ingestion CSV produced by ingestion/generate_data.py
// (columns: ioc_id,indicator,type,feed,first_seen,age_days,label).
std::vector<RawRecord> read_raw_csv(const std::string& path);

// A feature row, matching features/feature_extraction.py's output schema.
struct FeatureRow {
    std::string ioc_id;
    std::string indicator;
    std::string type;
    int    n_feeds;
    double velocity;
    double age_days;
    double whois_age_days;
    double volume_zscore;
    std::string label;
};

void write_feature_csv(const std::string& path, const std::vector<FeatureRow>& rows);
std::vector<FeatureRow> read_feature_csv(const std::string& path);

// A scored+flagged row, matching models/scoring.py's final output schema.
struct ScoredRow {
    FeatureRow features;
    double iso_forest_score;
    double autoencoder_score;
    double trust_score;
    std::string verdict;
};

void write_scored_csv(const std::string& path, const std::vector<ScoredRow>& rows);
