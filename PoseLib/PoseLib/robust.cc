// Copyright (c) 2021, Viktor Larsson
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
//     * Redistributions of source code must retain the above copyright
//       notice, this list of conditions and the following disclaimer.
//
//     * Redistributions in binary form must reproduce the above copyright
//       notice, this list of conditions and the following disclaimer in the
//       documentation and/or other materials provided with the distribution.
//
//     * Neither the name of the copyright holder nor the
//       names of its contributors may be used to endorse or promote products
//       derived from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL COPYRIGHT HOLDERS OR CONTRIBUTORS BE LIABLE
// FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
// (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
// LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
// ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
// SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

#include "robust.h"

#include "PoseLib/robust/utils.h"
#include <iostream>
// #include <Eigen/StdVector> 

// // Eigen::Vector3d 등을 std::vector에 넣을 때 정렬 문제를 해결합니다.
// EIGEN_DEFINE_STL_VECTOR_SPECIALIZATION(Eigen::Vector3d)
// EIGEN_DEFINE_STL_VECTOR_SPECIALIZATION(Eigen::Vector2d)
namespace poselib {

RansacStats estimate_absolute_pose(const std::vector<Point2D> &points2D, const std::vector<Point3D> &points3D,
                                   const Camera &camera, const RansacOptions &ransac_opt,
                                   const BundleOptions &bundle_opt, CameraPose *pose, std::vector<char> *inliers, int runRefine) {

    std::vector<Point2D> points2D_calib(points2D.size());
    for (size_t k = 0; k < points2D.size(); ++k) {
        camera.unproject(points2D[k], &points2D_calib[k]);
    }

    RansacOptions ransac_opt_scaled = ransac_opt;
    ransac_opt_scaled.max_reproj_error /= camera.focal();

    RansacStats stats = ransac_pnp(points2D_calib, points3D, ransac_opt_scaled, pose, inliers,runRefine);

    if (runRefine){
        if (stats.num_inliers > 3) {
            // Collect inlier for additional bundle adjustment
            std::vector<Point2D> points2D_inliers;
            std::vector<Point3D> points3D_inliers;
            points2D_inliers.reserve(points2D.size());
            points3D_inliers.reserve(points3D.size());

            // We re-scale with focal length to improve numerics in the opt.
            const double scale = 1.0 / camera.focal();
            Camera norm_camera = camera;
            norm_camera.rescale(scale);
            BundleOptions bundle_opt_scaled = bundle_opt;
            bundle_opt_scaled.loss_scale *= scale;
            for (size_t k = 0; k < points2D.size(); ++k) {
                if (!(*inliers)[k])
                    continue;
                points2D_inliers.push_back(points2D[k] * scale);
                points3D_inliers.push_back(points3D[k]);
            }

            bundle_adjust(points2D_inliers, points3D_inliers, norm_camera, pose, bundle_opt_scaled);
        }
    }

    return stats;
}

RansacStats estimate_absolute_pose_p2ori(const std::vector<Point2D> &points2D, const std::vector<Point3D> &points3D,
                                                               const Eigen::Matrix3d &R_ref,
                                                               const Eigen::Vector3d &t_ref,
                                                               const std::vector<double> &s_ref,
                                                               const std::vector<double> &c_ref,
                                                               const std::vector<double> &s_query,
                                                               const std::vector<double> &c_query,
                                                               const std::vector<Eigen::Vector2d> &p_ref,
                                                               const std::vector<double> &d,
                                                               const std::vector<Eigen::Vector3d> &n,
                                                               const std::vector<Eigen::Vector2d> &p_query,
                                   const Camera &camera, const RansacOptions &ransac_opt,
                                   const BundleOptions &bundle_opt, CameraPose *pose, std::vector<char> *inliers,int runRefine){

    std::vector<Point2D> points2D_calib(points2D.size());
    std::vector<Point2D> p_ref_calib(p_ref.size());
    std::vector<Point2D> p_query_calib(p_query.size());
    for (size_t k = 0; k < points2D.size(); ++k) {
        camera.unproject(points2D[k], &points2D_calib[k]);
    }
    for (size_t k = 0; k < p_ref.size(); ++k) {
        camera.unproject(p_ref[k], &p_ref_calib[k]);
        camera.unproject(p_query[k], &p_query_calib[k]);
    }

    RansacOptions ransac_opt_scaled = ransac_opt;
    ransac_opt_scaled.max_reproj_error /= camera.focal();

    RansacStats stats = ransac_pnp_p2ori(points2D_calib, points3D, 
                            R_ref,t_ref,s_ref,c_ref,s_query,c_query,p_ref_calib,d,n,p_query_calib,
                            ransac_opt_scaled, pose, inliers,runRefine);

    if (runRefine){
        if (stats.num_inliers > 2) {
            // Collect inlier for additional bundle adjustment
            std::vector<Point2D> points2D_inliers;
            std::vector<Point3D> points3D_inliers;
            points2D_inliers.reserve(points2D.size());
            points3D_inliers.reserve(points3D.size());

            // We re-scale with focal length to improve numerics in the opt.
            const double scale = 1.0 / camera.focal();
            Camera norm_camera = camera;
            norm_camera.rescale(scale);
            BundleOptions bundle_opt_scaled = bundle_opt;
            bundle_opt_scaled.loss_scale *= scale;
            for (size_t k = 0; k < points2D.size(); ++k) {
                if (!(*inliers)[k])
                    continue;
                points2D_inliers.push_back(points2D[k] * scale);
                points3D_inliers.push_back(points3D[k]);
            }
            
            bundle_adjust(points2D_inliers, points3D_inliers, norm_camera, pose, bundle_opt_scaled);
        }
    }
    return stats;
}


RansacStats estimate_generalized_absolute_pose(const std::vector<std::vector<Point2D>> &points2D,
                                               const std::vector<std::vector<Point3D>> &points3D,
                                               const std::vector<CameraPose> &camera_ext,
                                               const std::vector<Camera> &cameras, const RansacOptions &ransac_opt,
                                               const BundleOptions &bundle_opt, CameraPose *pose,
                                               std::vector<std::vector<char>> *inliers) {

    const size_t num_cams = cameras.size();

    // Normalize image points for the RANSAC
    std::vector<std::vector<Point2D>> points2D_calib;
    points2D_calib.resize(num_cams);
    double scaled_threshold = 0;
    size_t total_num_pts = 0;
    for (size_t cam_k = 0; cam_k < num_cams; ++cam_k) {
        const size_t pts = points2D[cam_k].size();
        points2D_calib[cam_k].resize(pts);
        for (size_t pt_k = 0; pt_k < pts; ++pt_k) {
            cameras[cam_k].unproject(points2D[cam_k][pt_k], &points2D_calib[cam_k][pt_k]);
        }
        total_num_pts += pts;
        scaled_threshold += (ransac_opt.max_reproj_error * pts) / cameras[cam_k].focal();
    }
    scaled_threshold /= static_cast<double>(total_num_pts);

    // TODO allow per-camera thresholds
    RansacOptions ransac_opt_scaled = ransac_opt;
    ransac_opt_scaled.max_reproj_error = scaled_threshold;

    RansacStats stats = ransac_gen_pnp(points2D_calib, points3D, camera_ext, ransac_opt_scaled, pose, inliers);

    if (stats.num_inliers > 3) {
        // Collect inlier for additional bundle adjustment
        std::vector<std::vector<Point2D>> points2D_inliers;
        std::vector<std::vector<Point3D>> points3D_inliers;
        points2D_inliers.resize(num_cams);
        points3D_inliers.resize(num_cams);

        for (size_t cam_k = 0; cam_k < num_cams; ++cam_k) {
            const size_t pts = points2D[cam_k].size();
            points2D_inliers[cam_k].reserve(pts);
            points3D_inliers[cam_k].reserve(pts);

            for (size_t pt_k = 0; pt_k < pts; ++pt_k) {
                if (!(*inliers)[cam_k][pt_k])
                    continue;
                points2D_inliers[cam_k].push_back(points2D[cam_k][pt_k]);
                points3D_inliers[cam_k].push_back(points3D[cam_k][pt_k]);
            }
        }

        generalized_bundle_adjust(points2D_inliers, points3D_inliers, camera_ext, cameras, pose, bundle_opt);
    }

    return stats;
}

RansacStats estimate_absolute_pose_pnpl(const std::vector<Point2D> &points2D, const std::vector<Point3D> &points3D,
                                        const std::vector<Line2D> &lines2D, const std::vector<Line3D> &lines3D,
                                        const Camera &camera, const RansacOptions &ransac_opt,
                                        const BundleOptions &bundle_opt, CameraPose *pose,
                                        std::vector<char> *inliers_points, std::vector<char> *inliers_lines) {

    std::vector<Point2D> points2D_calib(points2D.size());
    for (size_t k = 0; k < points2D.size(); ++k) {
        camera.unproject(points2D[k], &points2D_calib[k]);
    }

    std::vector<Line2D> lines2D_calib(lines2D.size());
    for (size_t k = 0; k < lines2D.size(); ++k) {
        camera.unproject(lines2D[k].x1, &lines2D_calib[k].x1);
        camera.unproject(lines2D[k].x2, &lines2D_calib[k].x2);
    }

    RansacOptions ransac_opt_scaled = ransac_opt;
    ransac_opt_scaled.max_reproj_error /= camera.focal();
    ransac_opt_scaled.max_epipolar_error /= camera.focal();

    RansacStats stats = ransac_pnpl(points2D_calib, points3D, lines2D_calib, lines3D, ransac_opt_scaled, pose,
                                    inliers_points, inliers_lines);

    if (stats.num_inliers > 3) {
        // Collect inlier for additional bundle adjustment
        std::vector<Point2D> points2D_inliers;
        std::vector<Point3D> points3D_inliers;
        points2D_inliers.reserve(points2D.size());
        points3D_inliers.reserve(points3D.size());
        for (size_t k = 0; k < inliers_points->size(); ++k) {
            if (!(*inliers_points)[k])
                continue;
            points2D_inliers.push_back(points2D_calib[k]);
            points3D_inliers.push_back(points3D[k]);
        }

        std::vector<Line2D> lines2D_inliers;
        std::vector<Line3D> lines3D_inliers;
        lines2D_inliers.reserve(lines2D.size());
        lines3D_inliers.reserve(lines3D.size());
        for (size_t k = 0; k < inliers_lines->size(); ++k) {
            if (!(*inliers_lines)[k])
                continue;
            lines2D_inliers.push_back(lines2D_calib[k]);
            lines3D_inliers.push_back(lines3D[k]);
        }

        BundleOptions bundle_opt_scaled = bundle_opt;
        bundle_opt_scaled.loss_scale /= camera.focal();

        bundle_adjust(points2D_inliers, points3D_inliers, lines2D_inliers, lines3D_inliers, pose, bundle_opt_scaled,
                      bundle_opt_scaled);
    }

    return stats;
}

RansacStats estimate_relative_pose(const std::vector<Point2D> &points2D_1, const std::vector<Point2D> &points2D_2,
                                   const Camera &camera1, const Camera &camera2, const RansacOptions &ransac_opt,
                                   const BundleOptions &bundle_opt, CameraPose *pose, std::vector<char> *inliers) {

    const size_t num_pts = points2D_1.size();

    std::vector<Point2D> x1_calib(num_pts);
    std::vector<Point2D> x2_calib(num_pts);
    for (size_t k = 0; k < num_pts; ++k) {
        camera1.unproject(points2D_1[k], &x1_calib[k]);
        camera2.unproject(points2D_2[k], &x2_calib[k]);
    }

    RansacOptions ransac_opt_scaled = ransac_opt;
    ransac_opt_scaled.max_epipolar_error =
        ransac_opt.max_epipolar_error * 0.5 * (1.0 / camera1.focal() + 1.0 / camera2.focal());

    RansacStats stats = ransac_relpose(x1_calib, x2_calib, ransac_opt_scaled, pose, inliers);

    if (stats.num_inliers > 5) {
        // Collect inlier for additional bundle adjustment
        // TODO: use camera models for this refinement!
        std::vector<Point2D> x1_inliers;
        std::vector<Point2D> x2_inliers;
        x1_inliers.reserve(stats.num_inliers);
        x2_inliers.reserve(stats.num_inliers);

        for (size_t k = 0; k < num_pts; ++k) {
            if (!(*inliers)[k])
                continue;
            x1_inliers.push_back(x1_calib[k]);
            x2_inliers.push_back(x2_calib[k]);
        }

        BundleOptions scaled_bundle_opt = bundle_opt;
        scaled_bundle_opt.loss_scale = bundle_opt.loss_scale * 0.5 * (1.0 / camera1.focal() + 1.0 / camera2.focal());

        refine_relpose(x1_inliers, x2_inliers, pose, scaled_bundle_opt);
    }

    return stats;
}

RansacStats estimate_fundamental(const std::vector<Point2D> &x1, const std::vector<Point2D> &x2,
                                 const RansacOptions &ransac_opt, const BundleOptions &bundle_opt, Eigen::Matrix3d *F,
                                 std::vector<char> *inliers) {

    const size_t num_pts = x1.size();
    if (num_pts < 7) {
        return RansacStats();
    }

    Eigen::Matrix3d T1, T2;
    std::vector<Point2D> x1_norm = x1;
    std::vector<Point2D> x2_norm = x2;

    // We normalize points here to improve conditioning. Note that the normalization
    // only ammounts to a uniform rescaling and shift of the image coordinate system
    // and the cost we minimize is equivalent to the cost in the original image
    double scale = normalize_points(x1_norm, x2_norm, T1, T2, true, true, true);
    RansacOptions ransac_opt_scaled = ransac_opt;
    ransac_opt_scaled.max_epipolar_error /= scale;
    BundleOptions bundle_opt_scaled = bundle_opt;
    bundle_opt_scaled.loss_scale /= scale;

    RansacStats stats = ransac_fundamental(x1_norm, x2_norm, ransac_opt_scaled, F, inliers);

    if (stats.num_inliers > 7) {
        // Collect inlier for additional non-linear refinement
        std::vector<Point2D> x1_inliers;
        std::vector<Point2D> x2_inliers;
        x1_inliers.reserve(stats.num_inliers);
        x2_inliers.reserve(stats.num_inliers);

        for (size_t k = 0; k < num_pts; ++k) {
            if (!(*inliers)[k])
                continue;
            x1_inliers.push_back(x1_norm[k]);
            x2_inliers.push_back(x2_norm[k]);
        }

        refine_fundamental(x1_inliers, x2_inliers, F, bundle_opt_scaled);
    }

    *F = T2.transpose() * (*F) * T1;
    *F /= F->norm();

    return stats;
}

RansacStats estimate_homography(const std::vector<Point2D> &x1, const std::vector<Point2D> &x2,
                                const RansacOptions &ransac_opt, const BundleOptions &bundle_opt, Eigen::Matrix3d *H,
                                std::vector<char> *inliers) {

    const size_t num_pts = x1.size();
    if (num_pts < 4) {
        return RansacStats();
    }

    Eigen::Matrix3d T1, T2;
    std::vector<Point2D> x1_norm = x1;
    std::vector<Point2D> x2_norm = x2;

    double scale = normalize_points(x1_norm, x2_norm, T1, T2, true, true, true);
    RansacOptions ransac_opt_scaled = ransac_opt;
    ransac_opt_scaled.max_reproj_error /= scale;
    BundleOptions bundle_opt_scaled = bundle_opt;
    bundle_opt_scaled.loss_scale /= scale;

    RansacStats stats = ransac_homography(x1_norm, x2_norm, ransac_opt_scaled, H, inliers);

    if (stats.num_inliers > 4) {
        // Collect inlier for additional non-linear refinement
        std::vector<Point2D> x1_inliers;
        std::vector<Point2D> x2_inliers;
        x1_inliers.reserve(stats.num_inliers);
        x2_inliers.reserve(stats.num_inliers);

        for (size_t k = 0; k < num_pts; ++k) {
            if (!(*inliers)[k])
                continue;
            x1_inliers.push_back(x1_norm[k]);
            x2_inliers.push_back(x2_norm[k]);
        }

        refine_homography(x1_inliers, x2_inliers, H, bundle_opt_scaled);
    }

    *H = T2.inverse() * (*H) * T1;
    *H /= H->norm();

    return stats;
}

RansacStats estimate_generalized_relative_pose(const std::vector<PairwiseMatches> &matches,
                                               const std::vector<CameraPose> &camera1_ext,
                                               const std::vector<Camera> &cameras1,
                                               const std::vector<CameraPose> &camera2_ext,
                                               const std::vector<Camera> &cameras2, const RansacOptions &ransac_opt,
                                               const BundleOptions &bundle_opt, CameraPose *relative_pose,
                                               std::vector<std::vector<char>> *inliers,
                                               int runRefine) {

    std::vector<PairwiseMatches> calib_matches = matches;
    for (PairwiseMatches &m : calib_matches) {
        for (size_t k = 0; k < m.x1.size(); ++k) {
            cameras2[m.cam_id2].unproject(m.x2[k], &m.x2[k]);
        }
    }

    double scaling_factor = 0;
    for (size_t k = 0; k < cameras2.size(); ++k) {
        scaling_factor += 1.0 / cameras2[k].focal();
    }
    scaling_factor /= cameras2.size();

    RansacOptions ransac_opt_scaled = ransac_opt;
    ransac_opt_scaled.max_epipolar_error *= scaling_factor;

    RansacStats stats = ransac_gen_relpose(calib_matches, camera1_ext, camera2_ext, ransac_opt_scaled, relative_pose, inliers, runRefine);
    
    if (runRefine){
        if (stats.num_inliers > 6) {
            // Collect inlier for additional bundle adjustment
            // TODO: use camera models for this refinement!
            // TODO: check that inliers are actually meaningfully distributed

            std::vector<PairwiseMatches> inlier_matches;
            inlier_matches.resize(calib_matches.size());
            for (size_t match_k = 0; match_k < matches.size(); ++match_k) {
                const PairwiseMatches &m = calib_matches[match_k];

                inlier_matches[match_k].cam_id1 = m.cam_id1;
                inlier_matches[match_k].cam_id2 = m.cam_id2;
                inlier_matches[match_k].x1.reserve(m.x1.size());
                inlier_matches[match_k].x2.reserve(m.x2.size());

                for (size_t k = 0; k < m.x1.size(); ++k) {
                    if ((*inliers)[match_k][k]) {
                        inlier_matches[match_k].x1.push_back(m.x1[k]);
                        inlier_matches[match_k].x2.push_back(m.x2[k]);
                    }
                }
            }

            BundleOptions scaled_bundle_opt = bundle_opt;
            scaled_bundle_opt.loss_scale *= scaling_factor;

            refine_generalized_relpose(inlier_matches, camera1_ext, camera2_ext, relative_pose, scaled_bundle_opt);
        }
    }
    return stats;
}


RansacStats estimate_p6l_relative_pose(const std::vector<Eigen::Vector2d> &points2D,
                                               const std::vector<Eigen::Vector3d> &points3D,
                                               const std::vector<Eigen::Vector3d> &lines3D, 
                                               const std::vector<Camera> &cameras1,
                                               const std::vector<Camera> &cameras2, const RansacOptions &ransac_opt,
                                               const BundleOptions &bundle_opt, CameraPose *relative_pose,
                                               std::vector<char> *inliers,
                                               int runRefine) {

    std::vector<Eigen::Vector2d> x1 = points2D;

    for (size_t k=0; k < points2D.size(); k++) {
        cameras1.at(0).unproject(x1[k], &x1[k]);
    }

    double scaling_factor = 0;
    for (size_t k = 0; k < cameras1.size(); ++k) {
        scaling_factor += 1.0 / cameras1[k].focal();
    }
    scaling_factor /= cameras1.size();

    RansacOptions ransac_opt_scaled = ransac_opt;
    ransac_opt_scaled.max_epipolar_error *= scaling_factor; 

    RansacStats stats = ransac_p6l_relpose(x1, points3D, lines3D, ransac_opt_scaled, relative_pose, inliers, runRefine);

    if (runRefine){
        std::vector<Eigen::Vector2d> points2D_inliers;
        std::vector<Eigen::Vector3d> points3D_inliers;
        std::vector<Eigen::Vector3d> lines3D_inliers;
        if (stats.num_inliers > 6){
            BundleOptions scaled_bundle_opt = bundle_opt;
            scaled_bundle_opt.loss_scale *= scaling_factor;
            // Collect inlier for additional bundle adjustment
            for (size_t pt_k=0;pt_k<x1.size();++pt_k){
                if (!(*inliers)[pt_k])
                    continue;
                points2D_inliers.push_back(x1[pt_k]);
                points3D_inliers.push_back(points3D[pt_k]);
                lines3D_inliers.push_back(lines3D[pt_k]);
            }

            refine_p6l_relpose(points2D_inliers, points3D_inliers, lines3D_inliers, relative_pose, ransac_opt_scaled, scaled_bundle_opt);
        }
    }

    return stats;
}

RansacStats estimate_l6p_absolute_pose( const std::vector<Eigen::Vector3d> &points3D,
                                        const std::vector<Eigen::Vector3d> &lines2D, 
                                        const std::vector<Eigen::Vector2d> &points2D,
                                        const std::vector<Camera> &cameras,
                                        const RansacOptions &ransac_opt,
                                        const BundleOptions &bundle_opt,
                                        CameraPose *absolute_pose,
                                        std::vector<char> *inliers,
                                        int runRefine) {
    // Calibrate
    std::vector<Point2D> points2D_calib(points2D.size());
    std::vector<Eigen::Vector3d> lines2D_calib(lines2D.size());
    lines2D_calib = lines2D;
    
    for (size_t k=0; k < points2D.size(); k++) {
        cameras.at(0).unproject(points2D[k], &points2D_calib[k]);
        // Re-calculate l3 -> l = (l1, l2, l3): l1*x_calib + l2*y_calib + l3 = 0
        const double l3 = -(lines2D[k][0] * points2D_calib[k][0] + lines2D[k][1] * points2D_calib[k][1]);
        lines2D_calib[k][2] = l3;
        lines2D_calib[k].normalize();
    }

    double scaling_factor = 0;
    for (size_t k = 0; k < cameras.size(); ++k) {
        scaling_factor += 1.0 / cameras[k].focal();
    }
    scaling_factor /= cameras.size();

    RansacOptions ransac_opt_scaled = ransac_opt;
    ransac_opt_scaled.max_epipolar_error *= scaling_factor; 

    RansacStats stats = ransac_l6p_abspose(points3D, lines2D_calib, ransac_opt_scaled, absolute_pose, inliers, runRefine);

    if (runRefine){
        std::vector<Eigen::Vector3d> points3D_inliers;
        std::vector<Eigen::Vector3d> lines2D_inliers;
        if (stats.num_inliers > 6){
            BundleOptions scaled_bundle_opt = bundle_opt;
            scaled_bundle_opt.loss_scale *= scaling_factor;
            // Collect inlier for additional bundle adjustment
            for (size_t pt_k=0;pt_k<points3D.size();++pt_k){
                if (!(*inliers)[pt_k])
                    continue;
                points3D_inliers.push_back(points3D[pt_k]);
                lines2D_inliers.push_back(lines2D_calib[pt_k]);
            }
            refine_l6p_abspose(points3D_inliers, lines2D_inliers, absolute_pose, ransac_opt_scaled, scaled_bundle_opt);
        }
    }
    return stats;
}

RansacStats estimate_permu_2d_absolute_pose( const std::vector<Eigen::Vector2d> &points2D,
                                        const std::vector<Eigen::Vector3d> &points3D, 
                                        const std::vector<Camera> &cameras,
                                        const RansacOptions &ransac_opt,
                                        const BundleOptions &bundle_opt,
                                        CameraPose *relative_pose,
                                        std::vector<char> *line_inliers,
                                        int runRefine) { 

    std::vector<Point2D> points2D_calib(points2D.size());
    for (size_t k = 0; k < points2D.size(); ++k) {
        cameras[0].unproject(points2D[k], &points2D_calib[k]);
    }

    double scaling_factor = 0;
    for (size_t k = 0; k < cameras.size(); ++k) {
        scaling_factor += 1.0 / cameras[k].focal();
    }
    scaling_factor /= cameras.size();

    RansacOptions ransac_opt_scaled = ransac_opt; 
    RansacStats stats = ransac_permu_2d_abspose(points2D,points2D_calib, points3D, cameras[0], ransac_opt_scaled, relative_pose, line_inliers, runRefine);
    /*
    if (runRefine){
        std::vector<Eigen::Vector3d> points3D_recover_inlier;
        points3D_recover_inlier.reserve(points2D.size());
        std::vector<Eigen::Vector3d> points3D_non_recover_inlier;
        points3D_non_recover_inlier.reserve(points2D.size());    

        std::vector<Eigen::Vector3d> points3D_inliers;
        size_t line_inlier_i=0;
        size_t i=0;
        if (stats.num_inliers > 6){
            // Collect inlier for additional bundle adjustment
            ///////////////////////////
            // line_inlier =    [0,1,1,0,1,0,..] mask
            // line_inlier_i =  [x,0,1,x,2,...]
            // recovered_idx =  [2,5,21,...]
            //////////////////////////////
            for (size_t pt_k=0;pt_k<points3D.size();++pt_k){
                if (!(*line_inliers)[pt_k])
                    continue;

                if(recovered_idx[i] == line_inlier_i){
                    points3D_recover_inlier.push_back(points3D[pt_k]);
                    i+=1;
                }
                else{
                    points3D_non_recover_inlier.push_back(points3D[pt_k]);
                }
                // non_recovered_points2D_inliers.push_back(points2D[k] * scale);
                // points3D_inliers.push_back(points3D[k]);                    
                // points2D_inliers.push_back(points2D[pt_k]);
                // points3D_inliers.push_back(points3D[pt_k]);
                
                line_inlier_i+=1;
            }
            // recover 된 pt를 알아야 하마. 

            // std::cout << "gon---robust.cc final refine omits" <<std::endl;
            // refine_p6l_relpose(points2D_inliers, points3D_inliers, lines3D_inliers, relative_pose, ransac_opt_scaled, scaled_bundle_opt);
            std::vector<Point2D> recovered_points2D_calib(recovered_points2D_uncalib.size());
            for (size_t k = 0; k < recovered_points2D_uncalib.size(); ++k) {
                cameras[0].unproject(recovered_points2D_uncalib[k], &recovered_points2D_calib[k]);
            }            

            std::cout << "gon---robust.cc recovered_points2D_calib.size: " << recovered_points2D_calib.size() 
                            << "points3D_recover_inlier.size: " << points3D_recover_inlier.size()<<std::endl;
            bundle_adjust(recovered_points2D_calib, points3D_recover_inlier, relative_pose, bundle_opt);
            // refine_permu_2d_hybrid_pose(points3D_recover_inlier, recovered_points2D_calib,points3D_non_recover_inlier,lines2D_non_recover_inlier, pose, opt, p3P_bundle_opt,bundle_opt);
        }
    }
    */
    return stats;
}

// RansacStats estimate_l6p_absolute_pose_rayclouds(
//                                         const std::vector<Eigen::Vector3d> &points3D,
//                                         const std::vector<Eigen::Vector3d> &lines2D,
//                                         const std::vector<Eigen::Vector2d> &points2D,
//                                         const std::vector<Eigen::Vector2d> &anchors,
//                                         const std::vector<int> &anchor_indices,
//                                         const int &num_anchors, 
//                                         const std::vector<Camera> &cameras,
//                                         const RansacOptions &ransac_opt,
//                                         const BundleOptions &bundle_opt,
//                                         CameraPose *absolute_pose,
//                                         std::vector<char> *inliers,
//                                         int runRefine){

//     // Calibrate
//     std::vector<Point2D> points2D_calib(points2D.size());
//     std::vector<Point2D> anchors_calib(anchors.size());
//     std::vector<Eigen::Vector3d> lines2D_calib(lines2D.size());
//     lines2D_calib = lines2D;
    
//     for (size_t k=0; k < points2D.size(); k++) {
//         // Calibrate 2D point
//         cameras.at(0).unproject(points2D[k], &points2D_calib[k]);

//         // Re-calculate l3 -> l = (l1, l2, l3): l1*x_calib + l2*y_calib + l3 = 0
//         const double l3 = -(lines2D[k][0] * points2D_calib[k][0] + lines2D[k][1] * points2D_calib[k][1]);
//         lines2D_calib[k][2] = l3;
//         lines2D_calib[k].normalize();
//     }

//     // Calibrate anchor
//     for (size_t k=0; k < anchors.size(); k++) {
//         cameras.at(0).unproject(anchors[k], &anchors_calib[k]);
//     }

//     // 각 anchor당 할당된 lines2d, points3D 
//     size_t num_anchors = anchor_indices.size();
//     std::vector<std::vector<Point3D>> points3D_bucket(num_anchors, std::vector<Point3D>(points3D.size()));
//     std::vector<std::vector<Eigen::Vector3d>> lines2D_bucket(num_anchors, std::vector<Eigen::Vector3d>(lines2D.size()));

//     for (size_t k=0; k<points2D.size(); k++) {
//         int anchor_idx = anchor_indices[k];
//         points3D_bucket[anchor_idx].push_back(points3D[k]);
//         lines2D_bucket[anchor_idx].push_back(lines2D_calib[k]);
//     }
    
//     double scaling_factor = 0;
//     for (size_t k = 0; k < cameras.size(); ++k) {
//         scaling_factor += 1.0 / cameras[k].focal();
//     }
//     scaling_factor /= cameras.size();

//     RansacOptions ransac_opt_scaled = ransac_opt;
//     ransac_opt_scaled.max_epipolar_error *= scaling_factor; 

//     RansacStats stats = ransac_l6p_absolute_pose_rayclouds(points3D, points3D_bucket, lines2D, lines2D_bucket, anchor_indices, num_anchors, ransac_opt_scaled, absolute_pose, inliers, runRefine);

//     if (runRefine) {
//         std::vector<Eigen::Vector3d> points3D_inliers;
//         std::vector<Eigen::Vector3d> lines2D_inliers;
//         if (stats.num_inliers > 6){
//             BundleOptions scaled_bundle_opt = bundle_opt;
//             scaled_bundle_opt.loss_scale *= scaling_factor;
//             // Collect inlier for additional bundle adjustment
//             for (size_t pt_k=0;pt_k<points3D.size();++pt_k){
//                 if (!(*inliers)[pt_k])
//                     continue;
//                 points3D_inliers.push_back(points3D[pt_k]);
//                 lines2D_inliers.push_back(lines2D_calib[pt_k]);
//             }
//             refine_l6p_abspose(points3D_inliers, lines2D_inliers, absolute_pose, ransac_opt_scaled, scaled_bundle_opt);
//         }
//     }
//     return stats;
// }

RansacStats estimate_l6p_relative_pose_two_anchors_rayclouds( const std::vector<Eigen::Vector3d> &points3D,
                                        Eigen::Vector2d &anchor1, 
                                        Eigen::Vector2d &anchor2, 
                                        const std::vector<int> &anchor_indices, 
                                        const std::vector<Eigen::Vector2d> &points2D,
                                        const size_t &is_split,
                                        const std::vector<Camera> &cameras,
                                        const RansacOptions &ransac_opt,
                                        const BundleOptions &bundle_opt, CameraPose *relative_pose,
                                        std::vector<char> *inliers,
                                        int runRefine,
                                        int sample_mode) {
    
    std::vector<Point2D> points2D_calib(points2D.size());
    std::vector<Eigen::Vector3d> lines2D_calib(points2D.size());
    std::vector<Eigen::Vector3d> points3D_bucket1,points3D_bucket2;
    std::vector<Eigen::Vector3d> lines2D_calib_bucket1,lines2D_calib_bucket2;
    
    points3D_bucket1.reserve(points2D.size());
    points3D_bucket2.reserve(points2D.size());
    lines2D_calib_bucket1.reserve(points2D.size());
    lines2D_calib_bucket2.reserve(points2D.size());
    Eigen::Vector2d anchor1_calib, anchor2_calib, img_center;

    // calibrate anchor points
    cameras.at(0).unproject(anchor1, &anchor1_calib);
    cameras.at(0).unproject(anchor2, &anchor2_calib);
    // cameras.at(0).unproject(image_center, &img_center);
    // std::cout << "anchor1_calib:" << anchor1_calib << "anchor2_calib:" << anchor2_calib << "img_center:" << img_center << std::endl;
    
    if(is_split){
        // Calibrate 2D points
        for (size_t k=0; k < points2D.size(); k++) {
            cameras.at(0).unproject(points2D[k], &points2D_calib[k]);
            // Re-calculate l3 -> l = (l1, l2, l3): l1*x_calib + l2*y_calib + l3 = 0
            bool use_anchor1 = (anchor_indices[k] == 0);
            Eigen::Vector2d selected_anchor = use_anchor1 ? anchor1_calib : anchor2_calib;            

            const double l1 = -(points2D_calib[k][1]-selected_anchor[1]);
            const double l2 = points2D_calib[k][0]-selected_anchor[0];
            const double l3 = -(l1 * points2D_calib[k][0] + l2 * points2D_calib[k][1]);

            lines2D_calib[k][0] = l1;
            lines2D_calib[k][1] = l2;
            lines2D_calib[k][2] = l3;
            lines2D_calib[k].normalize();
            
            if(use_anchor1){
                points3D_bucket1.push_back(points3D[k]);
                lines2D_calib_bucket1.push_back(lines2D_calib[k]);
            }else{
                points3D_bucket2.push_back(points3D[k]);
                lines2D_calib_bucket2.push_back(lines2D_calib[k]);
            }
        }
    }
    else{
        for (size_t k=0; k < points2D.size(); k++) {
            cameras.at(0).unproject(points2D[k], &points2D_calib[k]);
            // Re-calculate l3 -> l = (l1, l2, l3): l1*x_calib + l2*y_calib + l3 = 0        
            bool use_anchor1 = (rand() % 2 == 0); 
            Eigen::Vector2d selected_anchor = use_anchor1 ? anchor1_calib : anchor2_calib;            
            const double l1 = -(points2D_calib[k][1]-selected_anchor[1]);
            const double l2 = points2D_calib[k][0]-selected_anchor[0];

            lines2D_calib[k][0] = l1;
            lines2D_calib[k][1] = l2;
            lines2D_calib[k][2] = 0.0;
            lines2D_calib[k].normalize();
            const double l3 = -(lines2D_calib[k][0] * points2D_calib[k][0] + lines2D_calib[k][1] * points2D_calib[k][1]);
            lines2D_calib[k][2] = l3;
            
            if(use_anchor1){
                points3D_bucket1.push_back(points3D[k]);
                lines2D_calib_bucket1.push_back(lines2D_calib[k]);
            }else{
                points3D_bucket2.push_back(points3D[k]);
                lines2D_calib_bucket2.push_back(lines2D_calib[k]);
            }
                        
        }
    }        
    
    std::cout << "points3D_bucket1 size: " << points3D_bucket1.size() << std::endl;
    std::cout << "points3D_bucket2 size: " << points3D_bucket2.size() << std::endl;
    std::cout << "lines2D_calib_bucket1 size: " << lines2D_calib_bucket1.size() << std::endl;
    std::cout << "lines2D_calib_bucket2 size: " << lines2D_calib_bucket2.size() << std::endl;
    
    double scaling_factor = 0;
    for (size_t k = 0; k < cameras.size(); ++k) {
        scaling_factor += 1.0 / cameras[k].focal();
    }
    scaling_factor /= cameras.size();

    RansacOptions ransac_opt_scaled = ransac_opt;
    ransac_opt_scaled.max_epipolar_error *= scaling_factor; 

    RansacStats stats = ransac_l6p_two_anchors_relpose(points3D, lines2D_calib, points3D_bucket1,points3D_bucket2,
                                                        lines2D_calib_bucket1,lines2D_calib_bucket2, ransac_opt_scaled, relative_pose, inliers, runRefine,sample_mode);


    if (runRefine){
        std::vector<Eigen::Vector3d> points3D_inliers;
        std::vector<Eigen::Vector3d> lines2D_inliers;
        // --- 수정: 메모리 재할당 방지를 위해 미리 공간 예약 ---
        points3D_inliers.reserve(points3D.size());
        lines2D_inliers.reserve(points3D.size());        
        if (stats.num_inliers > 6){
            BundleOptions scaled_bundle_opt = bundle_opt;
            scaled_bundle_opt.loss_scale *= scaling_factor;
            // Collect inlier for additional bundle adjustment
            for (size_t pt_k=0;pt_k<points3D.size();++pt_k){
                if (!(*inliers)[pt_k])
                    continue;
                points3D_inliers.push_back(points3D[pt_k]);
                lines2D_inliers.push_back(lines2D_calib[pt_k]);
            }
            refine_l6p_abspose(points3D_inliers, lines2D_inliers, relative_pose, ransac_opt_scaled, scaled_bundle_opt);
        }
    }
    return stats;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////

RansacStats estimate_hybrid_pose(const std::vector<Point2D> &points2D, const std::vector<Point3D> &points3D,
                                 const std::vector<PairwiseMatches> &matches2D_2D, const Camera &camera,
                                 const std::vector<CameraPose> &map_ext, const std::vector<Camera> &map_cameras,
                                 const RansacOptions &ransac_opt, const BundleOptions &bundle_opt, CameraPose *pose,
                                 std::vector<char> *inliers_2D_3D, std::vector<std::vector<char>> *inliers_2D_2D) {

    if (points2D.size() < 3) {
        // Not possible to generate minimal sample (until hybrid estimators are added into the ransac as well)
        return RansacStats();
    }

    // Compute normalized image points
    std::vector<PairwiseMatches> matches_calib = matches2D_2D;
    for (PairwiseMatches &m : matches_calib) {
        for (size_t k = 0; k < m.x1.size(); ++k) {
            map_cameras[m.cam_id1].unproject(m.x1[k], &m.x1[k]);
            camera.unproject(m.x2[k], &m.x2[k]);
        }
    }
    std::vector<Point2D> points2D_calib = points2D;
    for (size_t k = 0; k < points2D_calib.size(); ++k) {
        camera.unproject(points2D_calib[k], &points2D_calib[k]);
    }

    // TODO: different thresholds for 2D-2D and 2D-3D constraints
    double scaling_factor = 1.0 / camera.focal();
    for (size_t k = 0; k < map_cameras.size(); ++k) {
        scaling_factor += 1.0 / map_cameras[k].focal();
    }
    scaling_factor /= 1 + map_cameras.size();

    RansacOptions ransac_opt_scaled = ransac_opt;
    ransac_opt_scaled.max_reproj_error *= 1.0 / camera.focal();
    ransac_opt_scaled.max_epipolar_error *= scaling_factor;

    RansacStats stats = ransac_hybrid_pose(points2D_calib, points3D, matches_calib, map_ext, ransac_opt_scaled, pose,
                                           inliers_2D_3D, inliers_2D_2D);

    if (stats.num_inliers > 3) {
        // Collect inliers
        std::vector<Point2D> points2D_inliers;
        std::vector<Point3D> points3D_inliers;
        std::vector<PairwiseMatches> matches_inliers(matches_calib.size());
        points2D_inliers.reserve(points2D.size());
        points3D_inliers.reserve(points3D.size());

        for (size_t pt_k = 0; pt_k < inliers_2D_3D->size(); ++pt_k) {
            if ((*inliers_2D_3D)[pt_k]) {
                points2D_inliers.push_back(points2D_calib[pt_k]);
                points3D_inliers.push_back(points3D[pt_k]);
            }
        }

        for (size_t match_k = 0; match_k < inliers_2D_2D->size(); ++match_k) {
            matches_inliers[match_k].cam_id1 = matches_calib[match_k].cam_id1;
            matches_inliers[match_k].cam_id2 = matches_calib[match_k].cam_id2;

            matches_inliers[match_k].x1.reserve(matches_calib[match_k].x1.size());
            matches_inliers[match_k].x2.reserve(matches_calib[match_k].x1.size());

            for (size_t pt_k = 0; pt_k < (*inliers_2D_2D)[match_k].size(); ++pt_k) {
                if ((*inliers_2D_2D)[match_k][pt_k]) {
                    matches_inliers[match_k].x1.push_back(matches_calib[match_k].x1[pt_k]);
                    matches_inliers[match_k].x2.push_back(matches_calib[match_k].x2[pt_k]);
                }
            }
        }

        // TODO: a nicer way to scale the robust loss for the epipolar part
        refine_hybrid_pose(points2D_inliers, points3D_inliers, matches_inliers, map_ext, pose, bundle_opt,
                           bundle_opt.loss_scale * ransac_opt.max_epipolar_error / ransac_opt.max_reproj_error);
    }

    return stats;
}

RansacStats estimate_1D_radial_absolute_pose(const std::vector<Point2D> &points2D, const std::vector<Point3D> &points3D,
                                             const RansacOptions &ransac_opt, const BundleOptions &bundle_opt,
                                             CameraPose *pose, std::vector<char> *inliers) {
    if (points2D.size() < 5) {
        // Not possible to generate minimal sample
        return RansacStats();
    }

    // scale by the average norm (improves numerics in the bundle)
    double scale = 0.0;
    for (size_t k = 0; k < points2D.size(); ++k) {
        scale += points2D[k].norm();
    }
    scale = points2D.size() / scale;

    std::vector<Point2D> points2D_scaled = points2D;
    for (size_t k = 0; k < points2D_scaled.size(); ++k) {
        points2D_scaled[k] *= scale;
    }

    RansacOptions ransac_opt_scaled = ransac_opt;
    BundleOptions bundle_opt_scaled = bundle_opt;

    ransac_opt_scaled.max_reproj_error *= scale;
    bundle_opt_scaled.loss_scale *= scale;

    RansacStats stats = ransac_1D_radial_pnp(points2D_scaled, points3D, ransac_opt_scaled, pose, inliers);

    if (stats.num_inliers > 5) {
        // Collect inlier for additional bundle adjustment
        std::vector<Point2D> points2D_inliers;
        std::vector<Point3D> points3D_inliers;
        points2D_inliers.reserve(points2D.size());
        points3D_inliers.reserve(points3D.size());

        for (size_t k = 0; k < points2D.size(); ++k) {
            if (!(*inliers)[k])
                continue;
            points2D_inliers.push_back(points2D_scaled[k]);
            points3D_inliers.push_back(points3D[k]);
        }

        bundle_adjust_1D_radial(points2D_inliers, points3D_inliers, pose, bundle_opt_scaled);
    }

    return stats;
}

} // namespace poselib