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

#include "absolute_pose.h"

#include "PoseLib/robust/bundle.h"
#include "PoseLib/solvers/gp3p.h"
#include "PoseLib/solvers/p1p2ll.h"
#include "PoseLib/solvers/p2p1ll.h"
#include "PoseLib/solvers/p3ll.h"
#include "PoseLib/solvers/p3p.h"
#include "PoseLib/solvers/p5lp_radial.h"
#include "PoseLib/solvers/p6lp.h"
#include "PoseLib/solvers/p2ori.h"

#include <iostream>
namespace poselib {

void AbsolutePoseEstimator::generate_models(std::vector<CameraPose> *models) {
    sampler.generate_sample(&sample);
    for (size_t k = 0; k < sample_sz; ++k) {
        xs[k] = x[sample[k]].homogeneous().normalized();
        Xs[k] = X[sample[k]];
    }
    p3p(xs, Xs, models);
}

double AbsolutePoseEstimator::score_model(const CameraPose &pose, size_t *inlier_count) const {
    return compute_msac_score(pose, x, X, opt.max_reproj_error * opt.max_reproj_error, inlier_count);
}

void AbsolutePoseEstimator::refine_model(CameraPose *pose) const {
    BundleOptions bundle_opt;
    bundle_opt.loss_type = BundleOptions::LossType::TRUNCATED;
    bundle_opt.loss_scale = opt.max_reproj_error;
    bundle_opt.max_iterations = 25;

    // TODO: for high outlier scenarios, make a copy of (x,X) and find points close to inlier threshold
    // TODO: experiment with good thresholds for copy vs iterating full point set
    bundle_adjust(x, X, pose, bundle_opt);
}

void AbsolutePoseP2OriEstimator::generate_models(std::vector<CameraPose> *models) {

    // P2ORI 
    sampler.generate_sample(&sample);
    
    // Reserve memeory
    Eigen::Matrix3d R_ref_sample[2];
    Eigen::Vector3d t_ref_sample[2];
    double s_ref_sample[2];
    double c_ref_sample[2];
    double s_query_sample[2];
    double c_query_sample[2];
    Eigen::Vector2d p_ref_sample[2];
    double d_sample[2];
    Eigen::Vector3d n_sample[2];
    Eigen::Vector2d p_query_sample[2];    
    
    for (size_t k = 0; k < sample_sz; ++k) {
        R_ref_sample[k] = _R_ref;
        t_ref_sample[k] = _t_ref;
        s_ref_sample[k] = _s_ref[sample[k]];
        c_ref_sample[k] = _c_ref[sample[k]];
        s_query_sample[k] = _s_query[sample[k]];
        c_query_sample[k] = _c_query[sample[k]];
        p_ref_sample[k] = _p_ref[sample[k]];
        d_sample[k] = _d[sample[k]];
        n_sample[k] = _n[sample[k]];
        p_query_sample[k] = _p_query[sample[k]];
    }

    // Output
    std::vector<Eigen::Matrix3d> p2ori_Rsolns;
    std::vector<Eigen::Vector3d> p2ori_tsolns;    

    // Solve
    P2ORI::solve(R_ref_sample,t_ref_sample,s_ref_sample,c_ref_sample,s_query_sample,c_query_sample,p_ref_sample,d_sample,n_sample,p_query_sample,p2ori_Rsolns,p2ori_tsolns);
    models->clear();
    for (size_t i = 0; i < p2ori_Rsolns.size(); i++)
    {
        models->push_back(CameraPose(p2ori_Rsolns[i], p2ori_tsolns[i]));
    }    
}

double AbsolutePoseP2OriEstimator::score_model(const CameraPose &pose, size_t *inlier_count) const {
    return compute_msac_score(pose, x, X, opt.max_reproj_error * opt.max_reproj_error, inlier_count);
}

void AbsolutePoseP2OriEstimator::refine_model(CameraPose *pose) const {
    BundleOptions bundle_opt;
    bundle_opt.loss_type = BundleOptions::LossType::TRUNCATED;
    bundle_opt.loss_scale = opt.max_reproj_error;
    bundle_opt.max_iterations = 25;

    bundle_adjust(x, X, pose, bundle_opt);
}




void GeneralizedAbsolutePoseEstimator::generate_models(std::vector<CameraPose> *models) {
    draw_sample(sample_sz, num_pts_camera, &sample, rng);

    for (size_t k = 0; k < sample_sz; ++k) {
        const size_t cam_k = sample[k].first;
        const size_t pt_k = sample[k].second;
        ps[k] = camera_centers[cam_k];
        xs[k] = rig_poses[cam_k].derotate(x[cam_k][pt_k].homogeneous().normalized());
        Xs[k] = X[cam_k][pt_k];
    }
    gp3p(ps, xs, Xs, models);
}

double GeneralizedAbsolutePoseEstimator::score_model(const CameraPose &pose, size_t *inlier_count) const {
    const double sq_threshold = opt.max_reproj_error * opt.max_reproj_error;
    double score = 0;
    *inlier_count = 0;
    size_t cam_inlier_count;
    for (size_t k = 0; k < num_cams; ++k) {
        CameraPose full_pose;
        full_pose.q = quat_multiply(rig_poses[k].q, pose.q);
        full_pose.t = rig_poses[k].rotate(pose.t) + rig_poses[k].t;

        score += compute_msac_score(full_pose, x[k], X[k], sq_threshold, &cam_inlier_count);
        *inlier_count += cam_inlier_count;
    }
    return score;
}

void GeneralizedAbsolutePoseEstimator::refine_model(CameraPose *pose) const {
    BundleOptions bundle_opt;
    bundle_opt.loss_type = BundleOptions::LossType::TRUNCATED;
    bundle_opt.loss_scale = opt.max_reproj_error;
    bundle_opt.max_iterations = 25;
    generalized_bundle_adjust(x, X, rig_poses, pose, bundle_opt);
}

void AbsolutePosePointLineEstimator::generate_models(std::vector<CameraPose> *models) {
    draw_sample(sample_sz, num_data, &sample, rng);

    size_t pt_idx = 0;
    size_t line_idx = 0;
    for (size_t k = 0; k < sample_sz; ++k) {
        size_t idx = sample[k];
        if (idx < points2D.size()) {
            // we sampled a point correspondence
            xs[pt_idx] = points2D[idx].homogeneous();
            xs[pt_idx].normalize();
            Xs[pt_idx] = points3D[idx];
            pt_idx++;
        } else {
            // we sampled a line correspondence
            idx -= points2D.size();
            ls[line_idx] = lines2D[idx].x1.homogeneous().cross(lines2D[idx].x2.homogeneous());
            ls[line_idx].normalize();
            Cs[line_idx] = lines3D[idx].X1;
            Vs[line_idx] = lines3D[idx].X2 - lines3D[idx].X1;
            Vs[line_idx].normalize();
            line_idx++;
        }
    }

    if (pt_idx == 3 && line_idx == 0) {
        p3p(xs, Xs, models);
    } else if (pt_idx == 2 && line_idx == 1) {
        p2p1ll(xs, Xs, ls, Cs, Vs, models);
    } else if (pt_idx == 1 && line_idx == 2) {
        p1p2ll(xs, Xs, ls, Cs, Vs, models);
    } else if (pt_idx == 0 && line_idx == 3) {
        p3ll(ls, Cs, Vs, models);
    }
}

double AbsolutePosePointLineEstimator::score_model(const CameraPose &pose, size_t *inlier_count) const {
    size_t point_inliers, line_inliers;
    double score_pt =
        compute_msac_score(pose, points2D, points3D, opt.max_reproj_error * opt.max_reproj_error, &point_inliers);
    double score_l =
        compute_msac_score(pose, lines2D, lines3D, opt.max_epipolar_error * opt.max_epipolar_error, &line_inliers);
    *inlier_count = point_inliers + line_inliers;
    return score_pt + score_l;
}

void AbsolutePosePointLineEstimator::refine_model(CameraPose *pose) const {
    BundleOptions bundle_opt;
    bundle_opt.loss_type = BundleOptions::LossType::TRUNCATED;
    bundle_opt.loss_scale = opt.max_reproj_error;
    bundle_opt.max_iterations = 25;

    BundleOptions line_bundle_opt;
    line_bundle_opt.loss_type = BundleOptions::LossType::TRUNCATED;
    line_bundle_opt.loss_scale = opt.max_epipolar_error;

    bundle_adjust(points2D, points3D, lines2D, lines3D, pose, bundle_opt, line_bundle_opt);
}

void Radial1DAbsolutePoseEstimator::generate_models(std::vector<CameraPose> *models) {
    sampler.generate_sample(&sample);
    for (size_t k = 0; k < sample_sz; ++k) {
        xs[k] = x[sample[k]].normalized();
        Xs[k] = X[sample[k]];
    }
    p5lp_radial(xs, Xs, models);
}

double Radial1DAbsolutePoseEstimator::score_model(const CameraPose &pose, size_t *inlier_count) const {
    return compute_msac_score_1D_radial(pose, x, X, opt.max_reproj_error * opt.max_reproj_error, inlier_count);
}

void Radial1DAbsolutePoseEstimator::refine_model(CameraPose *pose) const {
    BundleOptions bundle_opt;
    bundle_opt.loss_type = BundleOptions::LossType::TRUNCATED;
    bundle_opt.loss_scale = opt.max_reproj_error;
    bundle_opt.max_iterations = 25;

    // TODO: for high outlier scenarios, make a copy of (x,X) and find points close to inlier threshold
    // TODO: experiment with good thresholds for copy vs iterating full point set

    bundle_adjust_1D_radial(x, X, pose, bundle_opt);
}


void l6pAbsolutePoseEstimator::generate_models(std::vector<CameraPose> *models) {
    
    // Select 6 points
    draw_sample(6, points3D.size(), &sample, rng); 

    for (size_t k = 0; k < 6; ++k) {
        Xs[k] = points3D[sample[k]];
        ls[k] = lines2D[sample[k]];
    }

    // Solves for camera pose such that: l'*(R*X+t) = 0
    // Relies on the E3Q3 solver from
    //    Kukelova et al., Efficient Intersection of Three Quadrics and Applications in Computer Vision, CVPR 2016
    p6lp(ls, Xs, models);
}

double l6pAbsolutePoseEstimator::score_model(const CameraPose &pose, size_t *inlier_count) const {
    /*
    Borrow implementation from Geppert et al.
    : https://github.com/colmap/privacy_preserving_sfm/blob/master/src/estimators/utils.cc#L40
    // Note that this code might not be as nice as Eigen expressions,
    // but it is significantly faster in various tests.
    */
    *inlier_count = 0;
    double cost = 0;
    double c = 0.0;
    double eps = 1e-9;

    // Projection model: World -> Cam
    Eigen::Matrix<double, 3, 4> proj_matrix;
    proj_matrix = pose.Rt();
    const double P_00 = proj_matrix(0, 0);
    const double P_01 = proj_matrix(0, 1);
    const double P_02 = proj_matrix(0, 2);
    const double P_03 = proj_matrix(0, 3);
    const double P_10 = proj_matrix(1, 0);
    const double P_11 = proj_matrix(1, 1);
    const double P_12 = proj_matrix(1, 2);
    const double P_13 = proj_matrix(1, 3);
    const double P_20 = proj_matrix(2, 0);
    const double P_21 = proj_matrix(2, 1);
    const double P_22 = proj_matrix(2, 2);
    const double P_23 = proj_matrix(2, 3); 

    double sq_th = opt.max_epipolar_error * opt.max_epipolar_error;

    for (size_t match_k = 0; match_k < lines2D.size(); ++match_k) {
        
        Eigen::Vector3d l = lines2D[match_k]; // 2D line
        const double X_0 = points3D[match_k](0); // 3D point (X) 
        const double X_1 = points3D[match_k](1); // 3D point (Y)
        const double X_2 = points3D[match_k](2); // 3D point (Z)

        // Project 3D point from world to camera.
        const double px_2 = P_20 * X_0 + P_21 * X_1 + P_22 * X_2 + P_23;

        // Check if 3D point is in front of camera.
        if (px_2 > eps){
            const double px_0 = P_00 * X_0 + P_01 * X_1 + P_02 * X_2 + P_03;
            const double px_1 = P_10 * X_0 + P_11 * X_1 + P_12 * X_2 + P_13;
            const double inv_px_2 = 1.0 / px_2;
            
            // compute residual
            c = (double) (px_0 * l(0) * inv_px_2 + px_1 * l(1) * inv_px_2 + l(2)) / (double)(sqrt(l(0) * l(0) + l(1) * l(1)));

            // MSAC type cost
            if (c*c < sq_th){
                (*inlier_count)++;
                cost += (c*c);            
            } else{
                cost += sq_th;
            }
        } else {
            cost += sq_th;
        }
    }
    return cost;
}

void l6pAbsolutePoseEstimator::refine_model(CameraPose *pose) const {
    
    BundleOptions bundle_opt;
    bundle_opt.loss_type = BundleOptions::LossType::TRUNCATED;
    bundle_opt.loss_scale = opt.max_epipolar_error;
    bundle_opt.max_iterations = 25;

    // Inliers
    std::vector<Eigen::Vector3d> points3D_refine;
    std::vector<Eigen::Vector3d> lines2D_refine;

    // Projection model: World -> Cam
    Eigen::Matrix<double, 3, 4> proj_matrix;
    proj_matrix = pose->Rt();
    const double P_00 = proj_matrix(0, 0);
    const double P_01 = proj_matrix(0, 1);
    const double P_02 = proj_matrix(0, 2);
    const double P_03 = proj_matrix(0, 3);
    const double P_10 = proj_matrix(1, 0);
    const double P_11 = proj_matrix(1, 1);
    const double P_12 = proj_matrix(1, 2);
    const double P_13 = proj_matrix(1, 3);
    const double P_20 = proj_matrix(2, 0);
    const double P_21 = proj_matrix(2, 1);
    const double P_22 = proj_matrix(2, 2);
    const double P_23 = proj_matrix(2, 3); 

    double c = 0.0;
    const double eps = 1e-9;
    double sq_th = opt.max_epipolar_error * opt.max_epipolar_error;

    // Get inliers
    for (size_t match_k = 0; match_k < points3D.size(); ++match_k) {
        
        Eigen::Vector3d l = lines2D[match_k]; // 2D line
        const double X_0 = points3D[match_k](0); // 3D point (X) 
        const double X_1 = points3D[match_k](1); // 3D point (Y)
        const double X_2 = points3D[match_k](2); // 3D point (Z)

        // Project 3D point from world to camera.
        const double px_2 = P_20 * X_0 + P_21 * X_1 + P_22 * X_2 + P_23;

        // Check if 3D point is in front of camera.
        if (px_2 > eps){
            const double px_0 = P_00 * X_0 + P_01 * X_1 + P_02 * X_2 + P_03;
            const double px_1 = P_10 * X_0 + P_11 * X_1 + P_12 * X_2 + P_13;
            const double inv_px_2 = 1.0 / px_2;
            
            // compute residual
            c = (double) (px_0 * l(0) * inv_px_2 + px_1 * l(1) * inv_px_2 + l(2)) / (double)(sqrt(l(0) * l(0) + l(1) * l(1)));

            // MSAC type cost
            if (c*c < sq_th){
                points3D_refine.push_back(points3D[match_k]);
                lines2D_refine.push_back(lines2D[match_k]);
            } else{
                continue;
            }
        } else {
            continue;
        }
    }
    
    // Refinement fuction using only inlier sets!
    refine_l6p_abspose(points3D_refine, lines2D_refine, pose, opt, bundle_opt);
}


void Permutation2DAbsolutePoseEstimator::generate_models(std::vector<CameraPose> *models) {

    // Select 6 points
    draw_sample(6, points3D.size(), &sample, rng); 

    for (size_t k = 0; k < 6; ++k) {
        Xs[k] = points3D[sample[k]];
        xs[k] = points2D_calib[sample[k]];

        ls_set[2*k] = Eigen::Vector3d(1.0, 0.0, -xs[k](0)); // lx = [1,0,-x1]
        ls_set[2*k+1] =Eigen::Vector3d(0.0, 1.0, -xs[k](1)); // ly = [0,1,-x2]
    }
     
    models->clear();
    models_candidate.clear();
    
    // Iterate for 2^6=64 cases
    for(const auto &comb: poselib::binary_6combination) {
        
        ls.clear();
        
        // ls_set: [[l1_x or l1_y], [l2_x or l2_y], ..., [l6_x or l6_y]]
        for(size_t k=0; k<6; ++k){
            ls[k] = ls_set[k*2+comb[k]];
        }

        // l^T * (Rx+t) = 0  
        p6lp(ls, Xs, &models_candidate);
        
        if(models_candidate.size()>0){
            for(const auto &m: models_candidate){
                models->push_back(m); ////each 8 poses
            }
        }
    }
} 

double Permutation2DAbsolutePoseEstimator::score_model(const CameraPose &pose, size_t *inlier_count) const {
    /*
    Borrow implementation from Geppert et al.
    : https://github.com/colmap/privacy_preserving_sfm/blob/master/src/estimators/utils.cc#L40
    // Note that this code might not be as nice as Eigen expressions,
    // but it is significantly faster in various tests.
    */

   //각 key point에 해당하는 게 l1인지 l2인지 모름
    *inlier_count = 0;
    double cost = 0;
    double c, c_1, c_2 = 0.0;
    double eps = 1e-9;

    // Projection model: World -> Cam
    Eigen::Matrix<double, 3, 4> proj_matrix;
    proj_matrix = pose.Rt();
    const double P_00 = proj_matrix(0, 0);
    const double P_01 = proj_matrix(0, 1);
    const double P_02 = proj_matrix(0, 2);
    const double P_03 = proj_matrix(0, 3);
    const double P_10 = proj_matrix(1, 0);
    const double P_11 = proj_matrix(1, 1);
    const double P_12 = proj_matrix(1, 2);
    const double P_13 = proj_matrix(1, 3);
    const double P_20 = proj_matrix(2, 0);
    const double P_21 = proj_matrix(2, 1);
    const double P_22 = proj_matrix(2, 2); 
    const double P_23 = proj_matrix(2, 3); 

    double sq_th_line = opt.max_epipolar_error * opt.max_epipolar_error; // l6p threshold

    for (size_t match_k = 0; match_k < points2D_uncalib.size(); ++match_k) {
        
        Eigen::Vector2d x_uncalib = points2D_uncalib[match_k]; // 2D point
        const double X_0 = points3D[match_k](0); // 3D point (X) 
        const double X_1 = points3D[match_k](1); // 3D point (Y)
        const double X_2 = points3D[match_k](2); // 3D point (Z)

        // Project 3D point from world to camera.
        const double px_2 = P_20 * X_0 + P_21 * X_1 + P_22 * X_2 + P_23;

        // Check if 3D point is in front of camera.
        if (px_2 > eps){
            const double px_0 = P_00 * X_0 + P_01 * X_1 + P_02 * X_2 + P_03;
            const double px_1 = P_10 * X_0 + P_11 * X_1 + P_12 * X_2 + P_13;
            const double inv_px_2 = 1.0 / px_2;
            
            // compute residual
            Eigen::Vector2d px_proj_uncalib(0.0, 0.0);
            camera.project(Eigen::Vector2d(px_0* inv_px_2, px_1 * inv_px_2), &px_proj_uncalib);

            c_1 = (double) (px_proj_uncalib(0) - x_uncalib(0)); // x_dist
            c_2 = (double) (px_proj_uncalib(1) - x_uncalib(1)); // y_dist
            
            if(abs(c_1)<abs(c_2)){ //x coord is correct
                c = c_1;
            }
            else{ // y coord is correct
                c = c_2;
            }
                
            // MSAC type cost
            if (c*c < sq_th_line){
                (*inlier_count)++;
                cost += (c*c);      
            } else{
                cost += sq_th_line;
            }
            
        } else { // out of cheirality
            cost += sq_th_line;
        }
    }

    return cost;
}

std::unordered_map<int, std::vector<Eigen::Vector2d>> Permutation2DAbsolutePoseEstimator::hash_points(
                                                                const std::vector<Eigen::Vector2d>& points, double chunk_size)const {

    std::unordered_map<int, std::vector<Eigen::Vector2d>> hash_table;
    for (size_t idx = 0; idx < points.size(); ++idx) {
        int chunk = static_cast<int>(points[idx](0) / chunk_size);
        hash_table[chunk].push_back(points[idx]);
    }
    return hash_table;
}

std::vector<Eigen::Vector2d> Permutation2DAbsolutePoseEstimator::find_neighbors(const double& not_matching_axis_coord_of_proj_inlier, 
                                        std::unordered_map<int, std::vector<Eigen::Vector2d>>& hash_table, double chunk_size) const{

    int chunk_bin_num = static_cast<int>(not_matching_axis_coord_of_proj_inlier / chunk_size);
    std::vector<Eigen::Vector2d> neighbors;
    for (int dx : {-1, 0, 1}) {
        auto it = hash_table.find(chunk_bin_num + dx);
        if (it != hash_table.end()) {
            neighbors.insert(neighbors.end(), it->second.begin(), it->second.end());
        }
    }
    return neighbors;
}

char Permutation2DAbsolutePoseEstimator::check_correct_coord(const Eigen::Vector2d& xs, const Eigen::Vector2d& Xs_proj)const{
    double c1 = abs(Xs_proj(0) - xs(0));
    double c2 = abs(Xs_proj(1) - xs(1));
    if (c1 < c2) {
        return 'x';
    } else{
    return 'y';
    }
}

double Permutation2DAbsolutePoseEstimator::calculate_sym_error(const Eigen::Vector2d& xs_self, const Eigen::Vector2d& xs_candi, 
                                                            const Eigen::Vector2d& Xs_proj_self, const Eigen::Vector2d& Xs_proj_candi)const {
    /*
    xs_self -> 
    xs_candi -> 

    */
    double c1 = abs(Xs_proj_self(0) - xs_self(0));
    double c2 = abs(Xs_proj_self(1) - xs_self(1));
    double sym_score_1, sym_score_2;

    if (c1 < c2) { // x:correct, y is changed
        double a_l = Xs_proj_self[0];
        double a_r = xs_self[0];
        double b_l = Xs_proj_self[1];
        double b_r = xs_candi[1];
        sym_score_1 = std::sqrt((a_l - a_r) * (a_l - a_r) + (b_l - b_r) * (b_l - b_r));

        double c_l = Xs_proj_candi[0];
        double c_r = xs_candi[0];
        double d_l = Xs_proj_candi[1];
        double d_r = xs_self[1];
        sym_score_2 = std::sqrt((c_l - c_r) * (c_l - c_r) + (d_l - d_r) * (d_l - d_r));
    } else { // x is changed, y:correct
        double a_l = Xs_proj_self[0];
        double a_r = xs_candi[0];
        double b_l = Xs_proj_self[1];
        double b_r = xs_self[1];
        sym_score_1 = std::sqrt((a_l - a_r) * (a_l - a_r) + (b_l - b_r) * (b_l - b_r));

        double c_l = Xs_proj_candi[0];
        double c_r = xs_self[0];
        double d_l = Xs_proj_candi[1];
        double d_r = xs_candi[1];
        sym_score_2 = std::sqrt((c_l - c_r) * (c_l - c_r) + (d_l - d_r) * (d_l - d_r));        
    }

    return sym_score_1 + sym_score_2;
}

void Permutation2DAbsolutePoseEstimator::generate_keypoints_sets(const std::vector<Eigen::Vector2d>& keypoints_inlier, 
                             std::vector<Eigen::Vector2d>& keypoints_xset, 
                             std::vector<Eigen::Vector2d>& keypoints_yset) const{
    for (size_t i = 0; i < keypoints_inlier.size(); ++i) {
        Eigen::Vector2d point_x(keypoints_inlier[i](0) , i + 1);
        Eigen::Vector2d point_y(keypoints_inlier[i](1) , i + 1);
        keypoints_xset.push_back(point_x);
        keypoints_yset.push_back(point_y);
    }
}

void Permutation2DAbsolutePoseEstimator::recover_pt(const std::vector<Eigen::Vector2d> &keypoints_inlier_uncalib, // 2D point on image plane
                                                    const std::vector<Eigen::Vector2d> &points3D_proj_uncalib, // Re-projected 3D point onto image plane
                                                    std::vector<size_t> &points3D_recover_inlier_idx,
                                                    std::vector<Eigen::Vector2d> &recovered_pts2D_uncalib,
                                                    std::vector<size_t> &points3D_non_recover_inlier_idx,
                                                    std::vector<Eigen::Vector3d> &lines2D_non_recover_inlier,
                                                    std::vector<Eigen::Vector2d> &non_recovered_pts2D_uncalib) const {
    
    // keypoints_xset -> (x1, 1), (x2, 2), (x3, 3) ...
    // keypoints_yset -> (y1, 1), (y2, 2), (y3, 3) ...
    std::vector<Eigen::Vector2d> keypoints_xset;
    std::vector<Eigen::Vector2d> keypoints_yset;
    keypoints_xset.clear();
    keypoints_xset.reserve(keypoints_inlier_uncalib.size());
    keypoints_yset.clear();
    keypoints_yset.reserve(keypoints_inlier_uncalib.size());
    generate_keypoints_sets(keypoints_inlier_uncalib, keypoints_xset, keypoints_yset);
    double chunk_size = opt.chunk_size; 

    // Generate hash table
    auto hash_table_keypoint_x = hash_points(keypoints_xset, chunk_size);
    auto hash_table_keypoint_y = hash_points(keypoints_yset, chunk_size);
    const double eps_sym = opt.max_symmetric_error * 2; 

    for (size_t idx = 0; idx < points3D_proj_uncalib.size(); ++idx) {
        
        // Find closest axis and search neigbors in hash table
        char correct_coord = check_correct_coord(keypoints_inlier_uncalib[idx], points3D_proj_uncalib[idx]);
        std::vector<Eigen::Vector2d> neighbors;
        
        if (correct_coord == 'x') {
            neighbors = find_neighbors(points3D_proj_uncalib[idx][1], hash_table_keypoint_y, chunk_size);
        } else {
            neighbors = find_neighbors(points3D_proj_uncalib[idx][0], hash_table_keypoint_x, chunk_size);
        }

        std::vector<int> candidate;
        for (const auto& neighbor : neighbors) {
            int neighbor_id = static_cast<int>(neighbor(1));
            if (neighbor_id - 1 == static_cast<int>(idx)) continue;
            candidate.push_back(neighbor_id);
        }

        double best_score = std::numeric_limits<double>::infinity();
        double score= std::numeric_limits<double>::infinity();
        int best_cand_idx = -1;

        // Find the best candidate among neighbors
        // Calculate symemtric pose: candi_id starts from 1 not 0
        for (int candi_id : candidate) {
            score = calculate_sym_error(keypoints_inlier_uncalib[idx], keypoints_inlier_uncalib[candi_id - 1], points3D_proj_uncalib[idx], points3D_proj_uncalib[candi_id - 1]);
            if (score < best_score) {
                best_score = score;
                best_cand_idx = candi_id - 1;
            }
        }

        // If the score of point is in symmetric error threshold
        if (best_score < eps_sym){ // points3D_recover_inlier_idx, recovered_pts2D_uncalib -> Point Inliers
            points3D_recover_inlier_idx.push_back(idx);
            Eigen::Vector2d recovered_point2D_uncalib;
            if (correct_coord == 'x') {
                recovered_point2D_uncalib << keypoints_inlier_uncalib[idx](0), keypoints_inlier_uncalib[best_cand_idx](1);
            }
            else{
                recovered_point2D_uncalib << keypoints_inlier_uncalib[best_cand_idx](0), keypoints_inlier_uncalib[idx](1);
            }
            recovered_pts2D_uncalib.push_back(recovered_point2D_uncalib);            
        }
        else{ //points3D_non_recover_inlier_idx, lines2D_non_recover_inlier -> Line Inliers
            points3D_non_recover_inlier_idx.push_back(idx);
            Eigen::Vector3d line; 
            Eigen::Vector2d non_recovered_point2D_uncalib;
            non_recovered_point2D_uncalib << keypoints_inlier_uncalib[idx](0),keypoints_inlier_uncalib[idx](1);
            non_recovered_pts2D_uncalib.push_back(non_recovered_point2D_uncalib);

            if (correct_coord == 'x') {
                line << 1.0, 0.0, -keypoints_inlier_uncalib[idx](0);            
            }
            else{
                line << 0.0, 1.0, -keypoints_inlier_uncalib[idx](1);
            }
            lines2D_non_recover_inlier.push_back(line); 
        }
    }

}

void Permutation2DAbsolutePoseEstimator::refine_model(CameraPose *pose) const {

    // Inliers sets
    std::vector<Eigen::Vector3d> points3D_refine;
    std::vector<Eigen::Vector2d> points2D_uncalib_refine;
    std::vector<Eigen::Vector2d> points3D_proj_uncalib;
    std::vector<Eigen::Vector3d> lines2D_calib_refine;

    // Projection model: World -> Cam
    Eigen::Matrix<double, 3, 4> proj_matrix;
    proj_matrix = pose->Rt();
    const double P_00 = proj_matrix(0, 0);
    const double P_01 = proj_matrix(0, 1);
    const double P_02 = proj_matrix(0, 2);
    const double P_03 = proj_matrix(0, 3);
    const double P_10 = proj_matrix(1, 0);
    const double P_11 = proj_matrix(1, 1);
    const double P_12 = proj_matrix(1, 2);
    const double P_13 = proj_matrix(1, 3);
    const double P_20 = proj_matrix(2, 0);
    const double P_21 = proj_matrix(2, 1);
    const double P_22 = proj_matrix(2, 2);
    const double P_23 = proj_matrix(2, 3); 

    double c,c_1,c_2 = 0.0;
    const double eps = 1e-9;
    double sq_th_line = opt.max_epipolar_error * opt.max_epipolar_error;

    // Get inliers
    for (size_t match_k = 0; match_k < points3D.size(); ++match_k) {
        
        // 2D keypoints
        Eigen::Vector2d x_uncalib = points2D_uncalib[match_k]; // 2D keypoints in image plane 
        Eigen::Vector2d x_calib(0.0,0.0);
        camera.unproject(x_uncalib, &x_calib); // x_calib: 2D keypoint in normalized image plane

        // 2D lines (l1: x-axis, l2:y-axis)
        Eigen::Vector3d l_1; 
        l_1 << 1.0, 0.0, -x_calib(0); //l1 = [1,0,-x1]
        Eigen::Vector3d l_2;
        l_2 << 0.0, 1.0, -x_calib(1); //l2 = [0,1,-x2]    

        // 3D points in world coordinate
        const double X_0 = points3D[match_k](0); // 3D point (X) 
        const double X_1 = points3D[match_k](1); // 3D point (Y) 
        const double X_2 = points3D[match_k](2); // 3D point (Z) 

        // Project 3D point from world to camera.
        const double px_2 = P_20 * X_0 + P_21 * X_1 + P_22 * X_2 + P_23;

        // Check if 3D point is in front of camera.
        if (px_2 > eps){
            const double px_0 = P_00 * X_0 + P_01 * X_1 + P_02 * X_2 + P_03;
            const double px_1 = P_10 * X_0 + P_11 * X_1 + P_12 * X_2 + P_13;
            const double inv_px_2 = 1.0 / px_2;
            
            // Get re-projected 3D point, px_proj_uncalib -> 2D reprojected point in Image plane
            Eigen::Vector2d px_proj_uncalib(0.0,0.0);
            camera.project(Eigen::Vector2d(px_0* inv_px_2, px_1 * inv_px_2), &px_proj_uncalib);

            // Find closest axis
            c_1 = (double) (px_proj_uncalib(0) - x_uncalib(0));
            c_2 = (double) (px_proj_uncalib(1) - x_uncalib(1));            
            
            if(abs(c_1)<abs(c_2)){ //x coord is correct
                c=c_1;
            }
            else{
                c=c_2;
            }
            // MSAC type cost
            if (c*c < sq_th_line){
                points3D_refine.push_back(points3D[match_k]);
                points2D_uncalib_refine.push_back(points2D_uncalib[match_k]);
                
                // If close to x-axis
                if (c==c_1){
                    lines2D_calib_refine.push_back(l_1);
                }
                else{
                    lines2D_calib_refine.push_back(l_2);
                } 

                // Also save reprojected 3D points on Image plane
                points3D_proj_uncalib.push_back(px_proj_uncalib);

            } else{
                continue;
            }
        } else {
            continue;
        }
    }

    // Inliers
    std::vector<size_t> points3D_recover_inlier_idx; // Indices of 3D points matched with recoverd 2D keypoints
    std::vector<Eigen::Vector2d> recovered_pts2D_uncalib; // Recovered 2D keypoints in Image plane
    
    std::vector<size_t> points3D_non_recover_inlier_idx;  // Indices of 3D points matched with non-recoverd 2D keypoints
    std::vector<Eigen::Vector3d> lines2D_non_recover_inlier; // 2D line sets
    
    std::vector<Eigen::Vector2d> non_recovered_pts2D_uncalib; 
    std::vector<Eigen::Vector2d> recover_pair;

    points3D_recover_inlier_idx.clear(); //to recover using only projected 3D pts,
    points3D_recover_inlier_idx.reserve(points3D_refine.size());
    recovered_pts2D_uncalib.clear();
    recovered_pts2D_uncalib.reserve(points3D_refine.size());
    points3D_non_recover_inlier_idx.clear();
    points3D_non_recover_inlier_idx.reserve(points3D_refine.size());
    lines2D_non_recover_inlier.clear();
    lines2D_non_recover_inlier.reserve(points3D_refine.size());
    non_recovered_pts2D_uncalib.clear(); //for debug
    non_recovered_pts2D_uncalib.reserve(points3D_refine.size());//for debug

    // Recover 2D keypoints from Inlier set of line correspondeces
    // Input-> 2D keypoints (points2D_uncalib_refine) and its reprojected 3D points (points3D_proj_uncalib) on Image plane
    recover_pt(points2D_uncalib_refine, points3D_proj_uncalib,
     points3D_recover_inlier_idx, recovered_pts2D_uncalib, points3D_non_recover_inlier_idx, lines2D_non_recover_inlier, non_recovered_pts2D_uncalib);
    
    // Get points3D matched with recoverd 2D keypoints
    std::vector<Eigen::Vector3d> points3D_recover_inlier;
    points3D_recover_inlier.clear(); 
    points3D_recover_inlier.reserve(points3D_recover_inlier_idx.size());
    for (const auto & idx :points3D_recover_inlier_idx ){
        points3D_recover_inlier.push_back(points3D_refine[idx]);
    }

    // Get points3D matched with 2D lines
    std::vector<Eigen::Vector3d> points3D_non_recover_inlier;
    points3D_non_recover_inlier.clear(); 
    points3D_non_recover_inlier.reserve(points3D_non_recover_inlier_idx.size());    
    for (const auto & idx :points3D_non_recover_inlier_idx ){
        points3D_non_recover_inlier.push_back(points3D_refine[idx]);
    }    

    // Get recovered 2D keypoints in Normalized Image plane
    std::vector<Point2D> recovered_points2D_calib(recovered_pts2D_uncalib.size());
    for (size_t k = 0; k < recovered_pts2D_uncalib.size(); ++k) {
        camera.unproject(recovered_pts2D_uncalib[k], &recovered_points2D_calib[k]);
    }

    std::vector<Eigen::Vector3d> lines2D_non_recover_inlier_calib;
    for (size_t k = 0; k < lines2D_non_recover_inlier.size(); ++k) {
        Eigen::Vector2d non_recovered_pts2D_calib(0.0,0.0);
        camera.unproject(non_recovered_pts2D_uncalib[k], &non_recovered_pts2D_calib);
        if (lines2D_non_recover_inlier[k](0) == 1.0){
            lines2D_non_recover_inlier_calib.push_back(Eigen::Vector3d(1.0,0.0,-non_recovered_pts2D_calib(0)));
        }
        else if (lines2D_non_recover_inlier[k](1) == 1.0){
            lines2D_non_recover_inlier_calib.push_back(Eigen::Vector3d(0.0,1.0,-non_recovered_pts2D_calib(1)));
        }
    }


    // Refinement fuction using only inlier sets!
    BundleOptions bundle_opt;
    bundle_opt.loss_type = BundleOptions::LossType::TRUNCATED; 
    bundle_opt.loss_scale = opt.max_reproj_error;
    bundle_opt.max_iterations = 25;

    BundleOptions line_bundle_opt;
    line_bundle_opt.loss_type = BundleOptions::LossType::TRUNCATED;
    line_bundle_opt.loss_scale = opt.max_epipolar_error;
    line_bundle_opt.max_iterations = 25;

    // bundle_adjust(recovered_points2D_calib, points3D_recover_inlier, pose, bundle_opt);
    // refine_permu_2d_hybrid_pose(points3D_recover_inlier, recovered_points2D_calib, points3D_non_recover_inlier, lines2D_non_recover_inlier, pose, opt, bundle_opt, line_bundle_opt);
    refine_permu_2d_hybrid_pose(points3D_recover_inlier, recovered_points2D_calib, points3D_non_recover_inlier, lines2D_non_recover_inlier_calib, pose, opt, bundle_opt, line_bundle_opt);

}


// //////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// // // l6P pose estimation for 2D ray clouds
// void l6pRaycloudPoseEstimator::generate_models(std::vector<CameraPose> *models) {

//     // Iterate num_anchors
//     int cur_anchor_idx = 0;
//     std::vector<int> anchor_indices(num_anchors);

//     // Select 6 points
//     draw_sample(3, points3D_bucket1.size(), &sample1, rng); 
//     draw_sample(3, points3D_bucket2.size(), &sample2, rng); 

//     Xs[0] = points3D_bucket1[sample1[0]];
//     ls[0] = lines2D_bucket1[sample1[0]];
//     Xs[1] = points3D_bucket1[sample1[1]];
//     ls[1] = lines2D_bucket1[sample1[1]];
//     Xs[2] = points3D_bucket2[sample2[0]];
//     ls[2] = lines2D_bucket2[sample2[0]];

//     Xs[3] = points3D_bucket2[sample2[1]];
//     ls[3] = lines2D_bucket2[sample2[1]];
//     Xs[4] = points3D_bucket2[sample2[2]];
//     ls[4] = lines2D_bucket2[sample2[2]];
//     Xs[5] = points3D_bucket1[sample1[2]];
//     ls[5] = lines2D_bucket1[sample1[2]];

//     // Solves for camera pose such that: l'*(R*X+t) = 0
//     // Relies on the E3Q3 solver from
//     //    Kukelova et al., Efficient Intersection of Three Quadrics and Applications in Computer Vision, CVPR 2016
//     p6lp(ls, Xs, models);
// }

// double l6pRaycloudPoseEstimator::score_model(const CameraPose &pose, size_t *inlier_count) const {
//     /*
//     Borrow implementation from Geppert et al.
//     : https://github.com/colmap/privacy_preserving_sfm/blob/master/src/estimators/utils.cc#L40
//     // Note that this code might not be as nice as Eigen expressions,
//     // but it is significantly faster in various tests.
//     */
//     *inlier_count = 0;
//     double cost = 0;
//     double c = 0.0;
//     double eps = 1e-9;

//     // Projection model: World -> Cam
//     Eigen::Matrix<double, 3, 4> proj_matrix;
//     proj_matrix = pose.Rt();
//     const double P_00 = proj_matrix(0, 0);
//     const double P_01 = proj_matrix(0, 1);
//     const double P_02 = proj_matrix(0, 2);
//     const double P_03 = proj_matrix(0, 3);
//     const double P_10 = proj_matrix(1, 0);
//     const double P_11 = proj_matrix(1, 1);
//     const double P_12 = proj_matrix(1, 2);
//     const double P_13 = proj_matrix(1, 3);
//     const double P_20 = proj_matrix(2, 0);
//     const double P_21 = proj_matrix(2, 1);
//     const double P_22 = proj_matrix(2, 2);
//     const double P_23 = proj_matrix(2, 3); 

//     double sq_th = opt.max_epipolar_error * opt.max_epipolar_error;

//     for (size_t match_k = 0; match_k < lines2D.size(); ++match_k) {
        
//         Eigen::Vector3d l = lines2D[match_k]; // 2D line
//         const double X_0 = points3D[match_k](0); // 3D point (X) 
//         const double X_1 = points3D[match_k](1); // 3D point (Y)
//         const double X_2 = points3D[match_k](2); // 3D point (Z)

//         // Project 3D point from world to camera.
//         const double px_2 = P_20 * X_0 + P_21 * X_1 + P_22 * X_2 + P_23;

//         // Check if 3D point is in front of camera.
//         if (px_2 > eps){
//             const double px_0 = P_00 * X_0 + P_01 * X_1 + P_02 * X_2 + P_03;
//             const double px_1 = P_10 * X_0 + P_11 * X_1 + P_12 * X_2 + P_13;
//             const double inv_px_2 = 1.0 / px_2;
            
//             // compute residual
//             c = (double) (px_0 * l(0) * inv_px_2 + px_1 * l(1) * inv_px_2 + l(2)) / (double)(sqrt(l(0) * l(0) + l(1) * l(1)));

//             // MSAC type cost?
//             if (c*c < sq_th){
//                 (*inlier_count)++;
//                 cost += (c*c);            
//             } else{
//                 cost += sq_th;
//             }
//         } else {
//             cost += sq_th;
//         }
//     }
//     return cost;
// }

// void l6pRaycloudPoseEstimator::refine_model(CameraPose *pose) const {
    
//     BundleOptions bundle_opt;
//     bundle_opt.loss_type = BundleOptions::LossType::TRUNCATED;
//     bundle_opt.loss_scale = opt.max_epipolar_error;
//     bundle_opt.max_iterations = 25;

//     // Inliers
//     std::vector<Eigen::Vector3d> points3D_refine;
//     std::vector<Eigen::Vector3d> lines2D_refine;

//     // Projection model: World -> Cam
//     Eigen::Matrix<double, 3, 4> proj_matrix;
//     proj_matrix = pose->Rt();
//     const double P_00 = proj_matrix(0, 0);
//     const double P_01 = proj_matrix(0, 1);
//     const double P_02 = proj_matrix(0, 2);
//     const double P_03 = proj_matrix(0, 3);
//     const double P_10 = proj_matrix(1, 0);
//     const double P_11 = proj_matrix(1, 1);
//     const double P_12 = proj_matrix(1, 2);
//     const double P_13 = proj_matrix(1, 3);
//     const double P_20 = proj_matrix(2, 0);
//     const double P_21 = proj_matrix(2, 1);
//     const double P_22 = proj_matrix(2, 2);
//     const double P_23 = proj_matrix(2, 3); 

//     double c = 0.0;
//     const double eps = 1e-9;
//     // double sq_th = opt.max_epipolar_error * opt.max_epipolar_error;
//     double sq_th = 5 * opt.max_epipolar_error * opt.max_epipolar_error; // Generous refinement in local refinement

//     // Get inliers
//     for (size_t match_k = 0; match_k < points3D.size(); ++match_k) {
        
//         Eigen::Vector3d l = lines2D[match_k]; // 2D line
//         const double X_0 = points3D[match_k](0); // 3D point (X) 
//         const double X_1 = points3D[match_k](1); // 3D point (Y)
//         const double X_2 = points3D[match_k](2); // 3D point (Z)

//         // Project 3D point from world to camera.
//         const double px_2 = P_20 * X_0 + P_21 * X_1 + P_22 * X_2 + P_23;

//         // Check if 3D point is in front of camera.
//         if (px_2 > eps){
//             const double px_0 = P_00 * X_0 + P_01 * X_1 + P_02 * X_2 + P_03;
//             const double px_1 = P_10 * X_0 + P_11 * X_1 + P_12 * X_2 + P_13;
//             const double inv_px_2 = 1.0 / px_2;
            
//             // compute residual
//             c = (double) (px_0 * l(0) * inv_px_2 + px_1 * l(1) * inv_px_2 + l(2)) / (double)(sqrt(l(0) * l(0) + l(1) * l(1)));

//             // MSAC type cost
//             if (c*c < sq_th){
//                 points3D_refine.push_back(points3D[match_k]);
//                 lines2D_refine.push_back(lines2D[match_k]);
//             } else{
//                 continue;
//             }
//         } else {
//             continue;
//         }
//     }
    
//     // Refinement fuction using only inlier sets!
//     refine_l6p_abspose(points3D_refine, lines2D_refine, pose, opt, bundle_opt);
// }

void l6pTwoBucketGeneralizedRelativePoseEstimator::generate_models(std::vector<CameraPose> *models) {
    
    // // Select 6 points
    // std::cout << "points3D_bucket1.size():" << points3D_bucket1.size() << std::endl;
    // std::cout << "points3D_bucket2.size():" << points3D_bucket2.size() << std::endl;

    // sample_mode_ == 0: 기존 Balanced (3:3)
    if (sample_mode_ == 0) {
        draw_sample(3, points3D_bucket1.size(), &sample1, rng); 
        draw_sample(3, points3D_bucket2.size(), &sample2, rng);

        Xs[0] = points3D_bucket1[sample1[0]]; ls[0] = lines2D_bucket1[sample1[0]];
        Xs[1] = points3D_bucket1[sample1[1]]; ls[1] = lines2D_bucket1[sample1[1]];
        Xs[2] = points3D_bucket2[sample2[0]]; ls[2] = lines2D_bucket2[sample2[0]];

        Xs[3] = points3D_bucket2[sample2[1]]; ls[3] = lines2D_bucket2[sample2[1]];
        Xs[4] = points3D_bucket2[sample2[2]]; ls[4] = lines2D_bucket2[sample2[2]];
        Xs[5] = points3D_bucket1[sample1[2]]; ls[5] = lines2D_bucket1[sample1[2]];
    }
    // sample_mode_ == 1: Unbalanced (1:5)
    // Python에서 Swap했으므로, Bucket1이 항상 Sparse(1~2개)입니다.
    else if (sample_mode_ == 1) {
        // Bucket 1에서 1개 샘플링
        draw_sample(1, points3D_bucket1.size(), &sample1, rng);
        // Bucket 2에서 5개 샘플링
        draw_sample(5, points3D_bucket2.size(), &sample2, rng);

        // 중요: A1 행렬 (인덱스 0, 1, 2)이 Invertible 하려면
        // A1 안에 서로 다른 Anchor의 Line이 섞여 있어야 Rank Deficient를 피할 수 있습니다.
        
        // A1 구성: Bucket1(Sparse) 1개 + Bucket2(Dense) 2개
        Xs[0] = points3D_bucket2[sample2[1]]; ls[0] = lines2D_bucket2[sample2[1]]; // Dense Anchor
        Xs[1] = points3D_bucket2[sample2[0]]; ls[1] = lines2D_bucket2[sample2[0]]; // Dense Anchor
        Xs[2] = points3D_bucket1[sample1[0]]; ls[2] = lines2D_bucket1[sample1[0]]; // Sparse Anchor
        
        // A2 구성: Bucket2(Dense) 나머지 3개
        Xs[3] = points3D_bucket2[sample2[2]]; ls[3] = lines2D_bucket2[sample2[2]];
        Xs[4] = points3D_bucket2[sample2[3]]; ls[4] = lines2D_bucket2[sample2[3]];
        Xs[5] = points3D_bucket2[sample2[4]]; ls[5] = lines2D_bucket2[sample2[4]];
    }

    // Solves for camera pose such that: l'*(R*X+t) = 0
    // Relies on the E3Q3 solver from
    //    Kukelova et al., Efficient Intersection of Three Quadrics and Applications in Computer Vision, CVPR 2016
    p6lp(ls, Xs, models);
}

double l6pTwoBucketGeneralizedRelativePoseEstimator::score_model(const CameraPose &pose, size_t *inlier_count) const {
    /*
    Borrow implementation from Geppert et al.
    : https://github.com/colmap/privacy_preserving_sfm/blob/master/src/estimators/utils.cc#L40
    // Note that this code might not be as nice as Eigen expressions,
    // but it is significantly faster in various tests.
    */
    *inlier_count = 0;
    double cost = 0;
    double c = 0.0;
    double eps = 1e-9;

    // Projection model: World -> Cam
    Eigen::Matrix<double, 3, 4> proj_matrix;
    proj_matrix = pose.Rt();
    const double P_00 = proj_matrix(0, 0);
    const double P_01 = proj_matrix(0, 1);
    const double P_02 = proj_matrix(0, 2);
    const double P_03 = proj_matrix(0, 3);
    const double P_10 = proj_matrix(1, 0);
    const double P_11 = proj_matrix(1, 1);
    const double P_12 = proj_matrix(1, 2);
    const double P_13 = proj_matrix(1, 3);
    const double P_20 = proj_matrix(2, 0);
    const double P_21 = proj_matrix(2, 1);
    const double P_22 = proj_matrix(2, 2);
    const double P_23 = proj_matrix(2, 3); 

    double sq_th = opt.max_epipolar_error * opt.max_epipolar_error;

    for (size_t match_k = 0; match_k < lines2D.size(); ++match_k) {
        
        Eigen::Vector3d l = lines2D[match_k]; // 2D line
        const double X_0 = points3D[match_k](0); // 3D point (X) 
        const double X_1 = points3D[match_k](1); // 3D point (Y)
        const double X_2 = points3D[match_k](2); // 3D point (Z)

        // Project 3D point from world to camera.
        const double px_2 = P_20 * X_0 + P_21 * X_1 + P_22 * X_2 + P_23;

        // Check if 3D point is in front of camera.
        if (px_2 > eps){
            const double px_0 = P_00 * X_0 + P_01 * X_1 + P_02 * X_2 + P_03;
            const double px_1 = P_10 * X_0 + P_11 * X_1 + P_12 * X_2 + P_13;
            const double inv_px_2 = 1.0 / px_2;
            
            // compute residual
            c = (double) (px_0 * l(0) * inv_px_2 + px_1 * l(1) * inv_px_2 + l(2)) / (double)(sqrt(l(0) * l(0) + l(1) * l(1)));

            // MSAC type cost?
            if (c*c < sq_th){
                (*inlier_count)++;
                cost += (c*c);            
            } else{
                cost += sq_th;
            }
        } else {
            cost += sq_th;
        }
    }
    return cost;
}

void l6pTwoBucketGeneralizedRelativePoseEstimator::refine_model(CameraPose *pose) const {
    
    BundleOptions bundle_opt;
    bundle_opt.loss_type = BundleOptions::LossType::TRUNCATED;
    bundle_opt.loss_scale = opt.max_epipolar_error;
    bundle_opt.max_iterations = 25;

    // Inliers
    std::vector<Eigen::Vector3d> points3D_refine;
    std::vector<Eigen::Vector3d> lines2D_refine;

    // Projection model: World -> Cam
    Eigen::Matrix<double, 3, 4> proj_matrix;
    proj_matrix = pose->Rt();
    const double P_00 = proj_matrix(0, 0);
    const double P_01 = proj_matrix(0, 1);
    const double P_02 = proj_matrix(0, 2);
    const double P_03 = proj_matrix(0, 3);
    const double P_10 = proj_matrix(1, 0);
    const double P_11 = proj_matrix(1, 1);
    const double P_12 = proj_matrix(1, 2);
    const double P_13 = proj_matrix(1, 3);
    const double P_20 = proj_matrix(2, 0);
    const double P_21 = proj_matrix(2, 1);
    const double P_22 = proj_matrix(2, 2);
    const double P_23 = proj_matrix(2, 3); 

    double c = 0.0;
    const double eps = 1e-9;
    // double sq_th = opt.max_epipolar_error * opt.max_epipolar_error;
    double sq_th = 5 * opt.max_epipolar_error * opt.max_epipolar_error; // Generous refinement in local refinement

    // Get inliers
    for (size_t match_k = 0; match_k < points3D.size(); ++match_k) {
        
        Eigen::Vector3d l = lines2D[match_k]; // 2D line
        const double X_0 = points3D[match_k](0); // 3D point (X) 
        const double X_1 = points3D[match_k](1); // 3D point (Y)
        const double X_2 = points3D[match_k](2); // 3D point (Z)

        // Project 3D point from world to camera.
        const double px_2 = P_20 * X_0 + P_21 * X_1 + P_22 * X_2 + P_23;

        // Check if 3D point is in front of camera.
        if (px_2 > eps){
            const double px_0 = P_00 * X_0 + P_01 * X_1 + P_02 * X_2 + P_03;
            const double px_1 = P_10 * X_0 + P_11 * X_1 + P_12 * X_2 + P_13;
            const double inv_px_2 = 1.0 / px_2;
            
            // compute residual
            c = (double) (px_0 * l(0) * inv_px_2 + px_1 * l(1) * inv_px_2 + l(2)) / (double)(sqrt(l(0) * l(0) + l(1) * l(1)));

            // MSAC type cost
            if (c*c < sq_th){
                points3D_refine.push_back(points3D[match_k]);
                lines2D_refine.push_back(lines2D[match_k]);
            } else{
                continue;
            }
        } else {
            continue;
        }
    }
    
    // Refinement fuction using only inlier sets!
    refine_l6p_abspose(points3D_refine, lines2D_refine, pose, opt, bundle_opt);
}
//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////


} // namespace poselib