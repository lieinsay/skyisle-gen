#pragma once
#include "skyisle/island/local_watershed.hpp"

namespace skyisle::island {
struct ColumnRecharge {
    double metres_per_year=-1.;
    double inundated_metres_per_year=0.;
};

// Positive native climate basis functions share one finite autogenic chemical
// budget within each connected outcrop of the same limestone stratum.
std::vector<ColumnRecharge> survey_carbonate_recharge(const LocalMesh& mesh,
    const std::vector<int>& strata,const std::vector<double>& submerged_area,double seep_m_yr,
    LocalSolidLedger& ledger);
}
