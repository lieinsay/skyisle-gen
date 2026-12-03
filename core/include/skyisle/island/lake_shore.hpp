#pragma once
#include "skyisle/island/local_watershed.hpp"

namespace skyisle::island {
// Rework the known noncohesive fluvial mantle, in solid m³. The rock floor
// and unclassified cohesive material do not supply wave bedload.
void rework_lake_shores(LocalMesh&,const Config&,double years,LocalSolidLedger&);
}
