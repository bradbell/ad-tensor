// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
// SPDX-FileCopyrightText: Bradley M. Bell <bradbell@seanet.com>
// SPDX-FileContributor: 2026 Bradley M. Bell
// ----------------------------------------------------------------------------
// BEGIN_CPP
#include <gtest/gtest.h>
#include <ad_tensor/ad_tensor.hpp>
//
TEST(tests_adten, unary_sin)  {
    using ad_tensor::adten_t;
    using ad_tensor::vector;
    //
    // x, p, f
    vector<at::Tensor> x        = { torch::tensor( {-1.0, -1.0, -3.0} ) };
    vector<at::Tensor> p        = { torch::tensor( {1.0, 2.0} ) };
    auto               [ax, ap] = adten_t::start_recording(x, p);
    vector<adten_t>    ay       = { ax[0].sin(), ap[0].sin() };
    ad_tensor::adfn_t  f        = adten_t::stop_recording(ay, "f");
    //
    // v_all, y
    vector<at::Tensor> p_all = f.forward_par(p);
    vector<at::Tensor> v_all = f.forward_var(x, p_all);
    vector<at::Tensor> y     = f.get_range(v_all, p_all);
    EXPECT_TRUE( y[0].equal( x[0].sin() ) );
    EXPECT_TRUE( y[1].equal( p[0].sin() ) );
# if 0
    //
    // dx, dy
    vector<at::Tensor> dx = { torch::tensor( {3.0, 4.0, 5.0} ) };
    vector<at::Tensor> dy = f.forward_der(dx, v_all, p_all);
    EXPECT_TRUE( dy[0].equal( y[0] * dx[0] ) );
    EXPECT_TRUE( ad_tensor::not_defined( dy[1] ) );
    //
    // py, px
    vector<at::Tensor> py = {
        torch::tensor( {6.0, 7.0, 8.0} ) ,
        torch::tensor( {9.0, 10.0} )
    };
    vector<at::Tensor> px  = f.reverse_der(py, v_all, p_all);
    EXPECT_TRUE( px[0].equal( y[0] * py[0] ) );
# endif
}
// END_CPP
