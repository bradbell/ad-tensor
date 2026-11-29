// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
// SPDX-FileCopyrightText: Bradley M. Bell <bradbell@seanet.com>
// SPDX-FileContributor: 2026 Bradley M. Bell
// ----------------------------------------------------------------------------
/*
{xrst_begin unary_logdet usr}

Example Log Of Determinant
##########################
{xrst_literal ,
    BEGIN_CPP, END_CPP
}

{xrst_end unary_logdet}
*/
// BEGIN_CPP
#include <gtest/gtest.h>
#include <ad_tensor/ad_tensor.hpp>
//
TEST(examples_adten, unary_logdet)  {
    using ad_tensor::adten_t;
    using ad_tensor::vector;
    //
    // x_0, x_1, x_2, x_3
    double x_0 = 2.0, x_1 = 1.0, x_2= 4.0, x_3 = 3.0;
    //
    // det
    double det = x_0 * x_3 - x_1 * x_2;
    //
    // derivative_logdet
    at::Tensor derivative_logdet =
        torch::tensor({ {x_3, -x_2}, {-x_1, x_0} }) / det;
    //
    // v, f
    vector<at::Tensor> x = {
        torch::tensor( {
            {x_0, x_1},
            {x_2, x_3}
        } )
    };
    vector<adten_t>   ax = adten_t::start_recording(x);
    vector<adten_t>   ay = { ax[0].logdet() };
    ad_tensor::adfn_t f  = adten_t::stop_recording(ay, "f");
    //
    // y
    vector<at::Tensor> v_all = f.forward_var(x);
    vector<at::Tensor> y     = f.get_range(v_all);
    //
    // check
    at::Tensor check = torch::tensor( std::log( det ) );
    EXPECT_TRUE( y[0].allclose( check ) );
}
// END_CPP
