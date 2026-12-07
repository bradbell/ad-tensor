// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
// SPDX-FileCopyrightText: Bradley M. Bell <bradbell@seanet.com>
// SPDX-FileContributor: 2026 Bradley M. Bell
// ----------------------------------------------------------------------------
/*
{xrst_begin fit_2dim_benchmark ben}
{xrst_spell
    autograd
    gtest
    libtorch
    nd
}

Fitting A Polynomial Benchmark
##############################

Under Construction
******************
This is not yet a working benchmark.

Loss Function
*************
Let :math:`a \in \mathbf{R}^{na}` and :math:`b \in \mathbf{R}^{nb}`
be monotone increasing vectors. Let

.. math::

    c : \mathbf{R}^{na \times nb} \times \mathbf{R}^2 \rightarrow \mathbf{R}

where :math:`c(y, x)` is the piecewise bilinear spline with knot values

.. math::

    c[ y, (a_i , b_j) ] = y_{i, j}

Let :math:`d \in \mathbf{R}^{nd}` and :math:`e \in \mathbf{R}^{ne}` .
The loss function for this example is defined by

.. math::

    f(y) = \sum_{i=0}^{nd-1} \sum_{j=0}^{ne-1} \left(
        \sin( d_i ) \cos( e_j ) - c[ y, ( d_i,  e-j ) ]
    \right)^2

Implementation
==============
This code is part of the setup below:
{xrst_literal ,
    BEGIN_LOSS, END_LOSS
}

learn_ms
********
In the code below, gtest reports the total time for each test.
The plugin test also prints the value learn_ms, which is the time
in milliseconds for the learning loop; i.e., this does not include
the time to compile and link the plugin.

Setup
*****
{xrst_literal ,
    BEGIN_SETUP, END_SETUP
}

Autograd Code
*************
This case uses Libtorch's autograd to compute gradients of the loss function.
{xrst_literal ,
    BEGIN_AUTOGRAD, END_AUTOGRAD
}

AD Tensor Code
**************
This case records the loss function and
uses reverse mode to compute gradients.
{xrst_literal ,
    BEGIN_AD_TENSOR, END_AD_TENSOR
}

AD Tensor Record Gradient
*************************
This case records the reverse mode gradient and uses it to compute gradients,
{xrst_literal ,
    BEGIN_RECORD_GRADIENT, END_RECORD_GRADIENT
}

AD Tensor With Plugin
*********************
This case records the reverse mode gradient,
generates its source code, compiles and links its source code,
and then uses its plugin to compute gradients,
{xrst_literal ,
    BEGIN_PLUGIN, END_PLUGIN
}

{xrst_end fit_2dim_benchmark}
*/
// BEGIN_SETUP
#include <filesystem>
#include <gtest/gtest.h>
#include <torch/torch.h>
#include <ad_tensor/ad_tensor.hpp>
#include "lib/elapsed_ms.hpp"
#include "lib/interp2d.hpp"
//
namespace {
    //
    // vector, adten_t, adfn_t
    using ad_tensor::vector;
    using ad_tensor::adten_t;
    using ad_tensor::adfn_t;
    //
    // expected_relative_loss
    const double expected_relative_loss = 1e-3;
    //
    // learning_rate, number_learning_steps
    const double learning_rate         = 1e-3;
    const size_t number_learning_steps = 5000;
    //
    // options
    auto options = at::TensorOptions().dtype(torch::kFloat64);
    //
    // x_grid
    vector<at::Tensor> get_x_grid(void) {
        double  pi =  3.1415926535897932;
        int64_t na = 2;
        int64_t nb = 2;
        vector<at::Tensor> x_grid;
        x_grid.push_back(  torch::linspace(-pi, pi, na, options) );
        x_grid.push_back(  torch::linspace(-pi, pi, nb, options) );
        return x_grid;
    }
    vector<at::Tensor> x_grid = get_x_grid();
    //
    // x_data, y_data
    std::tuple<at::Tensor, at::Tensor> get_data(void) {
        int64_t nd = 2;
        int64_t ne = 2;
        double  pi =  3.1415926535897932;
        at::Tensor grid_0 = torch::linspace(-pi, pi, nd, options);
        at::Tensor grid_1 = torch::linspace(-pi, pi, ne, options);
        grid_0 = grid_0.view( {nd, 1} ).expand( {nd, ne} ).reshape( {nd*ne} );
        grid_1 = grid_1.view( {1, ne} ).expand( {nd, ne} ).reshape( {nd*ne} );
        //
        at::Tensor x_data = torch::stack( {grid_0, grid_1}, /*dim*/ 0);
        at::Tensor y_data = exp( grid_0 ) * exp( grid_1 );
        //
        return std::tuple<at::Tensor, at::Tensor>(x_data, y_data);
    }
    auto [ x_data, y_data ] =  get_data();
    //
    // initial_y_grid
    at::Tensor initial_y_grid(void) {
        int64_t nr = x_grid[0].size(0);
        int64_t nc = x_grid[1].size(0);
        return torch::zeros( {nr, nc}, options );
    }
    //
    // BEGIN_LOSS
    template<class TensorType>
    TensorType loss(const TensorType& ay_grid) {
        //
        // ax_grid
        vector<TensorType> ax_grid = {
            TensorType(x_grid[0]), TensorType(x_grid[1])
        };
        //
        // ax_data
        TensorType ax_data = TensorType(x_data);
        //
        // residual
        TensorType ay_value = interp2d(ax_data, ax_grid, ay_grid);
        TensorType ay_data  = TensorType(y_data);
        TensorType residual = (ay_data - ay_value);
        //
        TensorType numel = TensorType( torch::tensor( residual.numel() ) );
        return (residual * residual).sum() / numel;
    }
    // END_LOSS
    //
    // initial_autograd
    at::Tensor initial_autograd(void) {
        //
        // y_grid
        at::Tensor y_grid = initial_y_grid().set_requires_grad(true);
        //
        // initial_loss
        at::Tensor initial_loss = loss(y_grid);
        initial_loss.backward();
        //
        // grad
        return y_grid.grad();
    }
    //
    // initial_grad
    at::Tensor initial_grad = initial_autograd();
}
// END_SETUP
#if 0
TODO: Get the tests below to work
//
// BEGIN_AUTOGRAD
TEST(benchmarks_fit_2dim, autograd) {
    //
    // y_grid
    torch::Tensor y_grid = initial_y_grid().set_requires_grad(true);
    //
    // previous_time
    elapsed_ms();
    //
    // initial_loss, t
    double initial_loss      = loss(y_grid).item<double>();
    for(size_t t = 0; t < number_learning_steps; ++t) {
        //
        // loss_t
        torch::Tensor loss_t = loss(y_grid);
        loss_t.backward();
        //
        if( t % 100 == 0 ) {
            assert( y_grid.dtype() == torch::kFloat64 );
            double loss_value = loss_t.item<double>();
            double loss_grad  =
                torch::linalg_norm( y_grid.grad() ).item<double>();
            constexpr const char* fmt = "loss_value = {}, loss_grad = {}\n";
            std::cout << std::format(fmt, loss_value, loss_grad);
        }
        //
        // y_grid
        {   torch::NoGradGuard no_grad;
            //
            y_grid -= learning_rate * y_grid.grad();
        }
    }
    //
    // learn_ms
    // For this case learn_ms is near equal the total time reported by gtest
    // double learn_ms = elapsed_ms();
    // std::cout << "fit_2dim_autograd learn_ms = " << learn_ms << "\n";
    //
    // relative_loss
    double relative_loss = loss(y_grid).item<double>() / initial_loss;
    EXPECT_LT(relative_loss, expected_relative_loss);
}
// END_AUTOGRAD
//
//
// BEGIN_AD_TENSOR
TEST(benchmarks_fit_2dim, ad_tensor) {
    //
    // y_grid
    vector<at::Tensor> y_grid = { initial_y_grid() };
    //
    // ay_grid
    vector<adten_t> ay_grid = adten_t::start_recording(y_grid);
    //
    // adfn
    vector<adten_t> aloss = { loss(ay_grid[0]) };
    adfn_t adfn = adten_t::stop_recording(aloss, "adfn");
    adfn.optimize();
    //
    // previous_time
    elapsed_ms();
    //
    // dloss, initial_loss, t
    vector<at::Tensor> dloss = { torch::tensor(1.0) };
    double initial_loss      = loss(y_grid[0]).item<double>();
    for(size_t t = 0; t < number_learning_steps; ++t) {
        //
        // var_all
        vector<at::Tensor> var_all = adfn.forward_var(y_grid);
        //
        // grad
        vector<at::Tensor> grad  = adfn.reverse_der(dloss, var_all);
        //
        // check initial gradient
        if( t == 0 ) {
            std::cout << "initial_grad = \n" << initial_grad << "\n";
            std::cout << "grad[0] = \n" << grad[0] << "\n";
            EXPECT_TRUE( grad[0].allclose( initial_grad ) );
        }
        //
        // y_grid
        y_grid[0] -= learning_rate * grad[0];
    }
    //
    // learn_ms
    // For this case learn_ms is near equal the total time reported by gtest
    // double learn_ms = elapsed_ms();
    // std::cout << "fit_2dim_ad_tensor learn_ms = " << learn_ms << "\n";
    //
    // relative_loss
    double relative_loss = loss(y_grid[0]).item<double>() / initial_loss;
    EXPECT_LT(relative_loss, expected_relative_loss);
}
// END_AD_TENSOR
//
// BEGIN_RECORD_GRADIENT
TEST(benchmarks_fit_2dim, record_gradient) {
    //
    // c
    vector<at::Tensor> c;
    for(size_t j = 0; j < number_coefficients; ++j) {
        c.push_back( initial_c[j].clone() );
    }
    //
    // ac
    vector<adten_t> ac = adten_t::start_recording(c);
    //
    // agrid, adata
    adten_t agrid(grid);
    adten_t adata(data);
    //
    // f_loss
    vector<adten_t> aloss = { loss(ac, agrid, adata) };
    adfn_t f_loss = adten_t::stop_recording(aloss, "f_loss");
    //
    // ac
    ac = adten_t::start_recording(c);
    //
    // adloss
    vector<adten_t> adloss = { adten_t( torch::tensor(1.0) ) };
    //
    // avar_all
    vector<adten_t> avar_all = f_loss.forward_var(ac);
    //
    // agrad
    vector<adten_t> agrad  = f_loss.reverse_der(adloss, avar_all);
    //
    // f_grad
    adfn_t f_grad = adten_t::stop_recording(agrad, "f_grad");
    f_grad.optimize();
    //
    // previous_time
    elapsed_ms();
    //
    // initial_loss, t
    double initial_loss      = loss(c, grid, data).item<double>();
    for(size_t t = 0; t < number_learning_steps; ++t) {
        //
        // var_all
        vector<at::Tensor> var_all = f_grad.forward_var(c);
        //
        // grad
        vector<at::Tensor> grad  = f_grad.get_range(var_all);
        //
        // check initial gradient
        if( t == 0 ) {
            for(size_t j = 0; j < number_coefficients; ++j) {
                EXPECT_TRUE( grad[j].allclose( initial_grad[j] ) );
            }
        }
        //
        // c
        for(size_t j = 0; j < number_coefficients; ++j) {
            c[j] -= learning_rate * grad[j];
        }
    }
    //
    // learn_ms
    // For this case learn_ms is near equal the total time reported by gtest
    // double learn_ms = elapsed_ms();
    // std::cout << "fit_2dim_record_gradient learn_ms = " << learn_ms << "\n";
    //
    // relative_loss
    double relative_loss = loss(c, grid, data).item<double>() / initial_loss;
    EXPECT_LT(relative_loss, expected_relative_loss);
}
// END_RECORD_GRADIENT
//
// BEGIN_PLUGIN
#if INCLUDE_PLUGIN
TEST(benchmarks_fit_2dim, plugin) {
    //
    // fs, plugin
    namespace fs     = std::filesystem;
    namespace plugin = ad_tensor::plugin;
    //
    // c
    vector<at::Tensor> c;
    for(size_t j = 0; j < number_coefficients; ++j) {
        c.push_back( initial_c[j].clone() );
    }
    //
    // ac
    vector<adten_t> ac = adten_t::start_recording(c);
    //
    // agrid, adata
    adten_t agrid(grid);
    adten_t adata(data);
    //
    // f_loss
    vector<adten_t> aloss = { loss(ac, agrid, adata) };
    adfn_t f_loss = adten_t::stop_recording(aloss, "f_loss");
    //
    // ac
    ac = adten_t::start_recording(c);
    //
    // adloss
    vector<adten_t> adloss = { adten_t( torch::tensor(1.0) ) };
    //
    // avar_all
    vector<adten_t> avar_all = f_loss.forward_var(ac);
    //
    // agrad
    vector<adten_t> agrad  = f_loss.reverse_der(adloss, avar_all);
    //
    // f_grad
    adfn_t f_grad = adten_t::stop_recording(agrad, "f_grad");
    f_grad.optimize();
    //
    // source_path
    fs::path source_path  = fs::temp_directory_path() / "fit_2dim";
    if( fs::is_directory(source_path) ) {
        try {
            fs::remove_all(source_path);
        } catch(...) {
            EXPECT_TRUE(false);
        }
    }
    fs::create_directory( source_path );
    //
    try { fs::permissions(
        source_path, fs::perms::owner_all, fs::perm_options::replace
    ); } catch (...) {
        // cannot change permissions for source_path directory
        EXPECT_TRUE(false);
    }
    //
    // source_path: f_grad.cpp, f_grad.con
    f_grad.src_gen(source_path.string());
    //
    // src_gen_path/build
    bool quiet                   = true;
    bool use_installed_ad_tensor = false;
    plugin::build_lib(
        source_path, quiet, use_installed_ad_tensor
    );
    //
    // f_grad_plugin
    fs::path build_path        = source_path / "build";
    std::string plugin_lib     = "plugin_lib";
    std::string function_name  = f_grad.get_name();
    auto f_plugin = plugin::src_gen_fun(
        build_path, plugin_lib, function_name
    );
    //
    // previous_time
    elapsed_ms();
    //
    // dom_par, initial_loss, t
    vector<at::Tensor> dom_par;
    double initial_loss      = loss(c, grid, data).item<double>();
    for(size_t t = 0; t < number_learning_steps; ++t) {
        //
        // grad
        vector<at::Tensor> grad  = f_plugin(c, dom_par);
        //
        // check initial gradient
        if( t == 0 ) {
            for(size_t j = 0; j < number_coefficients; ++j) {
                EXPECT_TRUE( grad[j].allclose( initial_grad[j] ) );
            }
        }
        //
        // c
        for(size_t j = 0; j < number_coefficients; ++j) {
            c[j] -= learning_rate * grad[j];
        }
    }
    //
    // learn_ms
    double learn_ms = elapsed_ms();
    std::cout << "fit_2dim_plugin learn_ms = " << learn_ms << "\n";
    //
    // relative_loss
    double relative_loss = loss(c, grid, data).item<double>() / initial_loss;
    EXPECT_LT(relative_loss, expected_relative_loss);
}
#endif
// END_PLUGIN
#endif
