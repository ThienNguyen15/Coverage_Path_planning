/* =========================================================================
    cloud_fixture.hpp, small surface clouds shared by the unit tests

    1. CellSpec, writeCloud
       - One cell index and its normal, written as an ascii PCD file of cell
         centres into the temporary folder

    2. hollowBox
       - Closed shell of cells, every normal points out but the ones of the
         face at x index zero, which only a viewpoint inside the box can see
       - A hole half width above zero opens the face at the largest x index
   ========================================================================= */
#pragma once

#include <string>
#include <vector>
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <Eigen/Dense>

namespace fixture {

/* =========================================================================
    Surface cells of a test cloud, their PCD file and the hollow box
   ========================================================================= */
struct CellSpec {
    Eigen::Vector3i cell = Eigen::Vector3i::Zero();
    Eigen::Vector3f normal = Eigen::Vector3f::Zero();
};


inline std::string writeCloud(const std::string& name, const std::vector<CellSpec>& cells,
                              double rho)
{
    const std::filesystem::path path = std::filesystem::temp_directory_path() / name;
    std::ofstream f(path);
    f << "# .PCD v0.7\nVERSION 0.7\nFIELDS x y z normal_x normal_y normal_z\n"
      << "SIZE 4 4 4 4 4 4\nTYPE F F F F F F\nCOUNT 1 1 1 1 1 1\nWIDTH " << cells.size()
      << "\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS " << cells.size() << "\nDATA ascii\n";
    for (const CellSpec& c : cells) {
        const Eigen::Vector3d p = (c.cell.cast<double>() + Eigen::Vector3d::Constant(0.5)) * rho;
        f << p.x() << " " << p.y() << " " << p.z() << " " << c.normal.x() << " " << c.normal.y()
          << " " << c.normal.z() << "\n";
    }
    return path.string();
}


inline std::vector<CellSpec> hollowBox(int n, int hole_half)
{
    std::vector<CellSpec> cells;
    const int last = n - 1;
    for (int x = 0; x < n; ++x) {
        for (int y = 0; y < n; ++y) {
            for (int z = 0; z < n; ++z) {
                // Pick the normal of the first face the cell lies on, skip the inside
                Eigen::Vector3f normal(0.0f, 0.0f, 0.0f);
                if (x == 0 || x == last)
                    normal.x() = 1.0f;
                else if (y == 0 || y == last)
                    normal.y() = y == 0 ? -1.0f : 1.0f;
                else if (z == 0 || z == last)
                    normal.z() = z == 0 ? -1.0f : 1.0f;
                else
                    continue;
                const bool in_hole =
                    std::abs(y - n / 2) < hole_half && std::abs(z - n / 2) < hole_half;
                if (x == last && in_hole)
                    continue;
                cells.push_back({Eigen::Vector3i(x, y, z), normal});
            }
        }
    }
    return cells;
}

}  // namespace fixture
