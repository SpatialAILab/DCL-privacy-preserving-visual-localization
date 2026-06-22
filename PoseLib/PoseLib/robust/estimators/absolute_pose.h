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

#ifndef POSELIB_ROBUST_ESTIMATORS_ABSOLUTE_POSE_H
#define POSELIB_ROBUST_ESTIMATORS_ABSOLUTE_POSE_H

#include "PoseLib/camera_pose.h"
#include "PoseLib/robust/sampling.h"
#include "PoseLib/robust/utils.h"
#include "PoseLib/types.h"
#include "PoseLib/misc/colmap_models.h"

namespace poselib {

class AbsolutePoseEstimator {
  public:
    AbsolutePoseEstimator(const RansacOptions &ransac_opt, const std::vector<Point2D> &points2D,
                          const std::vector<Point3D> &points3D)
        : num_data(points2D.size()), opt(ransac_opt), x(points2D), X(points3D),
          sampler(num_data, sample_sz, opt.seed, opt.progressive_sampling, opt.max_prosac_iterations) {
        xs.resize(sample_sz);
        Xs.resize(sample_sz);
        sample.resize(sample_sz);
    }

    void generate_models(std::vector<CameraPose> *models);
    double score_model(const CameraPose &pose, size_t *inlier_count) const;
    void refine_model(CameraPose *pose) const;

    const size_t sample_sz = 3;
    const size_t num_data;

  private:
    const RansacOptions &opt;
    const std::vector<Point2D> &x;
    const std::vector<Point3D> &X;

    RandomSampler sampler;
    // pre-allocated vectors for sampling
    std::vector<Point3D> xs, Xs;
    std::vector<size_t> sample;
};


class AbsolutePoseP2OriEstimator {
  public:
    AbsolutePoseP2OriEstimator(const RansacOptions &ransac_opt, 
                              const std::vector<Point2D> &points2D,
                              const std::vector<Point3D> &points3D,
                              const Eigen::Matrix3d &R_ref,
                              const Eigen::Vector3d &t_ref,
                              const std::vector<double> &s_ref,
                              const std::vector<double> &c_ref,
                              const std::vector<double> &s_query,
                              const std::vector<double> &c_query,
                              const std::vector<Eigen::Vector2d> &p_ref,
                              const std::vector<double> &d,
                              const std::vector<Eigen::Vector3d> &n,
                              const std::vector<Eigen::Vector2d> &p_query)
        : num_data(points3D.size()), opt(ransac_opt), x(points2D), X(points3D),
        _R_ref(R_ref),_t_ref(t_ref),_s_ref(s_ref),_c_ref(c_ref),_s_query(s_query),_c_query(c_query),_p_ref(p_ref),_d(d),_n(n),_p_query(p_query),
        sampler(p_ref.size(), sample_sz, opt.seed, opt.progressive_sampling, opt.max_prosac_iterations) {
        xs.resize(sample_sz);
        Xs.resize(sample_sz);
        sample.resize(sample_sz);
    }

    void generate_models(std::vector<CameraPose> *models);
    double score_model(const CameraPose &pose, size_t *inlier_count) const;
    void refine_model(CameraPose *pose) const;

    const size_t sample_sz = 2;
    const size_t num_data;

  private:
    const RansacOptions &opt;
    const std::vector<Point2D> &x;
    const std::vector<Point3D> &X;
    
    const Eigen::Matrix3d &_R_ref;
    const Eigen::Vector3d &_t_ref;
    const std::vector<double> &_s_ref;
    const std::vector<double> &_c_ref;
    const std::vector<double> &_s_query;
    const std::vector<double> &_c_query;
    const std::vector<Eigen::Vector2d> &_p_ref;
    const std::vector<double> &_d;
    const std::vector<Eigen::Vector3d> &_n;
    const std::vector<Eigen::Vector2d> &_p_query;

    RandomSampler sampler;
    
    // pre-allocated vectors for sampling
    std::vector<Point3D> xs, Xs;
    std::vector<size_t> sample;
};


class GeneralizedAbsolutePoseEstimator {
  public:
    GeneralizedAbsolutePoseEstimator(const RansacOptions &ransac_opt, const std::vector<std::vector<Point2D>> &points2D,
                                     const std::vector<std::vector<Point3D>> &points3D,
                                     const std::vector<CameraPose> &camera_ext)
        : num_cams(points2D.size()), opt(ransac_opt), x(points2D), X(points3D), rig_poses(camera_ext) {
        rng = opt.seed;
        ps.resize(sample_sz);
        xs.resize(sample_sz);
        Xs.resize(sample_sz);
        sample.resize(sample_sz);
        camera_centers.resize(num_cams);
        for (size_t k = 0; k < num_cams; ++k) {
            camera_centers[k] = camera_ext[k].center();
        }

        num_data = 0;
        num_pts_camera.resize(num_cams);
        for (size_t k = 0; k < num_cams; ++k) {
            num_pts_camera[k] = points2D[k].size();
            num_data += num_pts_camera[k];
        }
    }

    void generate_models(std::vector<CameraPose> *models);
    double score_model(const CameraPose &pose, size_t *inlier_count) const;
    void refine_model(CameraPose *pose) const;

    const size_t sample_sz = 3;
    size_t num_data;
    const size_t num_cams;

  private:
    const RansacOptions &opt;
    const std::vector<std::vector<Point2D>> &x;
    const std::vector<std::vector<Point3D>> &X;
    const std::vector<CameraPose> &rig_poses;
    std::vector<Point3D> camera_centers;
    std::vector<size_t> num_pts_camera; // number of points in each camera

    RNG_t rng;
    // pre-allocated vectors for sampling
    std::vector<Point3D> ps, xs, Xs;
    std::vector<std::pair<size_t, size_t>> sample;
};

class AbsolutePosePointLineEstimator {
  public:
    AbsolutePosePointLineEstimator(const RansacOptions &ransac_opt, const std::vector<Point2D> &x,
                                   const std::vector<Point3D> &X, const std::vector<Line2D> &l,
                                   const std::vector<Line3D> &L)
        : num_data(x.size() + l.size()), opt(ransac_opt), points2D(x), points3D(X), lines2D(l), lines3D(L) {
        rng = opt.seed;
        xs.resize(sample_sz);
        Xs.resize(sample_sz);
        ls.resize(sample_sz);
        Cs.resize(sample_sz);
        Vs.resize(sample_sz);
        sample.resize(sample_sz);
    }

    void generate_models(std::vector<CameraPose> *models);
    double score_model(const CameraPose &pose, size_t *inlier_count) const;
    void refine_model(CameraPose *pose) const;

    const size_t sample_sz = 3;
    const size_t num_data;

  private:
    const RansacOptions &opt;
    const std::vector<Point2D> &points2D;
    const std::vector<Point3D> &points3D;
    const std::vector<Line2D> &lines2D;
    const std::vector<Line3D> &lines3D;

    RNG_t rng;
    // pre-allocated vectors for sampling
    std::vector<Point3D> xs, Xs, ls, Cs, Vs;
    std::vector<size_t> sample;
};

class Radial1DAbsolutePoseEstimator {
  public:
    Radial1DAbsolutePoseEstimator(const RansacOptions &ransac_opt, const std::vector<Point2D> &points2D,
                                  const std::vector<Point3D> &points3D)
        : num_data(points2D.size()), opt(ransac_opt), x(points2D), X(points3D),
          sampler(num_data, sample_sz, opt.seed, opt.progressive_sampling, opt.max_prosac_iterations) {
        xs.resize(sample_sz);
        Xs.resize(sample_sz);
        sample.resize(sample_sz);
    }

    void generate_models(std::vector<CameraPose> *models);
    double score_model(const CameraPose &pose, size_t *inlier_count) const;
    void refine_model(CameraPose *pose) const;

    const size_t sample_sz = 5;
    const size_t num_data;

  private:
    const RansacOptions &opt;
    const std::vector<Point2D> &x;
    const std::vector<Point3D> &X;

    RandomSampler sampler;
    // pre-allocated vectors for sampling
    std::vector<Point2D> xs;
    std::vector<Point3D> Xs;
    std::vector<size_t> sample;
};

class l6pAbsolutePoseEstimator {
  public:
    l6pAbsolutePoseEstimator(const RansacOptions &ransac_opt,
                                     const std::vector<Eigen::Vector3d> points3D,
                                     const std::vector<Eigen::Vector3d> lines2D)
        : opt(ransac_opt), points3D(points3D), lines2D(lines2D) {
        rng = opt.seed;
        Xs.resize(sample_sz);
        ls.resize(sample_sz);
        sample.resize(sample_sz);
        num_data = points3D.size();
    }

    void generate_models(std::vector<CameraPose> *models);
    double score_model(const CameraPose &pose, size_t *inlier_count) const;
    void refine_model(CameraPose *pose) const;

    const size_t sample_sz = 6;
    size_t num_data;

  private:
    const RansacOptions &opt;
    const std::vector<Eigen::Vector3d> points3D;
    const std::vector<Eigen::Vector3d> lines2D;

    RNG_t rng;
    // pre-allocated vectors for sampling
    std::vector<Eigen::Vector3d> Xs, ls;
    std::vector<size_t> sample;
};

class Permutation2DAbsolutePoseEstimator {
  public:
    Permutation2DAbsolutePoseEstimator(const RansacOptions &ransac_opt,
                                     const std::vector<Eigen::Vector3d> points3D,
                                     const std::vector<Eigen::Vector2d> &points2D_uncalib, 
                                     const std::vector<Eigen::Vector2d> &points2D_calib, 
                                     const Camera &camera)
        : opt(ransac_opt), points3D(points3D), points2D_uncalib(points2D_uncalib),points2D_calib(points2D_calib),camera(camera) {
        rng = opt.seed;
        Xs.resize(sample_sz);
        xs.resize(sample_sz);
        xs_uncalib.resize(sample_sz);
 
        models_candidate.reserve(8);
        ls.reserve(sample_sz);
        ls_set.resize(sample_sz*2);
        
        sample.resize(sample_sz);
        num_data = points3D.size();
    }

    void generate_models(std::vector<CameraPose> *models);
    double score_model(const CameraPose &pose, size_t *inlier_count) const;
    
    // recover points from Inlier set of line
    void recover_pt(const std::vector<Eigen::Vector2d> &keypoints_inlier,
                    const std::vector<Eigen::Vector2d> &points3D_proj_refine,
                    std::vector<size_t> &points3D_recover_inlier_idx,
                    std::vector<Eigen::Vector2d> &recovered_points2D_recover_inlier,
                    std::vector<size_t> &points3D_non_recover_inlier_idx,
                    std::vector<Eigen::Vector3d> &lines2D_non_recover_inlier,
                    std::vector<Eigen::Vector2d> &non_recovered_points2D_recover_inlier)const ;
    
    // Generate keypoints set S                      
    void generate_keypoints_sets(const std::vector<Eigen::Vector2d>& keypoints_inlier, 
                                std::vector<Eigen::Vector2d>& keypoints_xset, 
                                std::vector<Eigen::Vector2d>& keypoints_yset) const;      


    // Calculate symmetric error
    double calculate_sym_error(const Eigen::Vector2d& xs_self, const Eigen::Vector2d& xs_candi, 
                              const Eigen::Vector2d& Xs_proj_self, const Eigen::Vector2d& Xs_proj_candi)const ;

    // Find closest axis
    char check_correct_coord(const Eigen::Vector2d& xs, const Eigen::Vector2d& Xs_proj)const ;                                                            
    
    // Get neighbors along the found axis-aligned line
    std::vector<Eigen::Vector2d>  find_neighbors(const double& not_matching_axis_coord_of_proj_inlier, 
                                            std::unordered_map<int, std::vector<Eigen::Vector2d>>& hash_table, 
                                            double chunk_size)const ;

    // Hash table
    std::unordered_map<int, std::vector<Eigen::Vector2d>> hash_points(const std::vector<Eigen::Vector2d>& points, 
                                                              double chunk_size)const;                                        

    // Refinement
    void refine_model(CameraPose *pose) const;

    const size_t sample_sz = 6;
    size_t num_data;

  private:
    const RansacOptions &opt;
    const std::vector<Eigen::Vector3d> points3D;
    const std::vector<Eigen::Vector2d> points2D_uncalib,points2D_calib;

    RNG_t rng;
    // pre-allocated vectors for sampling
    std::vector<Eigen::Vector3d> Xs, ls;
    std::vector<Eigen::Vector3d> ls_set;
    std::vector<Eigen::Vector2d> xs,xs_uncalib;

    std::vector<size_t> sample;
    std::vector<Eigen::Vector2d> recover_xs;
    std::vector<Eigen::Vector2d> recoved_points2D;
    std::vector<poselib::CameraPose> models_candidate;

    Camera camera;
};

// class l6pRaycloudPoseEstimator {
//   public:
//     l6pRaycloudPoseEstimator(const RansacOptions &ransac_opt,
//                               const std::vector<Point3D> &points3D,
//                               const std::vector<std::vector<Point3D>> &points3D_bucket, 
//                               const std::vector<Eigen::Vector3d> &lines2D, 
//                               const std::vector<std::vector<Eigen::Vector3d>> &lines2D_bucket, 
//                               const std::vector<int> &anchor_indices,
//                               const int &num_anchors)

//         : opt(ransac_opt), points3D(points3D), points3D_bucket(points3D_bucket), lines2D(lines2D),
//               lines2D_bucket(lines2D_bucket) ,anchor_indices(anchor_indices), num_anchors(num_anchors){
//         rng = opt.seed;
//         Xs.resize(sample_sz);
//         ls.resize(sample_sz);
//         sample.resize(sample_sz);
//         num_data = points3D.size();
//     } 

//     void generate_models(std::vector<CameraPose> *models);
//     double score_model(const CameraPose &pose, size_t *inlier_count) const;
//     void refine_model(CameraPose *pose) const;

//     const size_t sample_sz = 6;
//     size_t num_data;

//   private:
//     const RansacOptions &opt;
//     const std::vector<Eigen::Vector3d> points3D;
//     const std::vector<std::vector<Eigen::Vector3d>> points3D_bucket;
//     const std::vector<Eigen::Vector3d> lines2D;
//     const std::vector<std::vector<Eigen::Vector3d>> lines2D_bucket;
//     const std::vector<int> anchor_indices;
//     const int num_anchors;

//     RNG_t rng;
//     // pre-allocated vectors for sampling
//     std::vector<Eigen::Vector3d> Xs, ls;
//     std::vector<size_t> sample;
// };

class l6pTwoBucketGeneralizedRelativePoseEstimator {
  public:
    l6pTwoBucketGeneralizedRelativePoseEstimator(const RansacOptions &ransac_opt,
                                     const std::vector<Eigen::Vector3d> &points3D,
                                     const std::vector<Eigen::Vector3d> &lines2D,
                                     const std::vector<Eigen::Vector3d> &points3D_bucket1,
                                     const std::vector<Eigen::Vector3d> &points3D_bucket2,
                                     const std::vector<Eigen::Vector3d> &lines2D_bucket1,
                                     const std::vector<Eigen::Vector3d> &lines2D_bucket2,
                                     int sample_mode = 0)
        : opt(ransac_opt), points3D(points3D), points3D_bucket1(points3D_bucket1), points3D_bucket2(points3D_bucket2),
              lines2D(lines2D) ,lines2D_bucket1(lines2D_bucket1),lines2D_bucket2(lines2D_bucket2),sample_mode_(sample_mode){
        rng = opt.seed;
        Xs.resize(sample_sz*2);
        ls.resize(sample_sz*2);

        // if (points3D_bucket1.size() < points3D_bucket2.size()) {
        //     sample1.resize(sample_min);
        //     sample2.resize(sample_max);
        // } else {
        //     sample1.resize(sample_max);
        //     sample2.resize(sample_min);
        // }

        // sample1.resize(sample_sz);
        // sample2.resize(sample_sz);
        if (sample_mode_ == 0) {
            sample1.resize(3); // 크기 확보
            sample2.resize(3);
            // ... (이하 기존 로직)
        }
        else if (sample_mode_ == 1) {
            sample1.resize(1); // Sparse용 1개
            sample2.resize(5); // Dense용 5개 확보 (중요!)
            // ... (이하 수정 로직)
        }        
        num_data = points3D.size();
    } 

    void generate_models(std::vector<CameraPose> *models);
    double score_model(const CameraPose &pose, size_t *inlier_count) const;
    void refine_model(CameraPose *pose) const;

    const size_t sample_sz = 3;
    // const size_t sample_max = 4;
    // const size_t sample_min = 2;
    size_t num_data;

  private:
    const RansacOptions &opt;
    const std::vector<Eigen::Vector3d> points3D, points3D_bucket1, points3D_bucket2;
    const std::vector<Eigen::Vector3d> lines2D, lines2D_bucket1, lines2D_bucket2;

    RNG_t rng;
    // pre-allocated vectors for sampling
    std::vector<Eigen::Vector3d> Xs, ls;
    std::vector<size_t> sample1,sample2;
    int sample_mode_;
};

} // namespace poselib

#endif
