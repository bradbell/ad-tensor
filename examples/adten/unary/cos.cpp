// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
// SPDX-FileCopyrightText: Bradley M. Bell <bradbell@seanet.com>
// SPDX-FileContributor: 2026 Bradley M. Bell
// ----------------------------------------------------------------------------
/*
{xrst_begin unary_cos usr}

Example Cosine Function
#######################
{xrst_literal ,
    BEGIN_CPP, END_CPP
}

{xrst_end unary_cos}
*/
// BEGIN_CPP
#include <gtest/gtest.h>
#include <ad_tensor/ad_tensor.hpp>
//
TEST(examples_adten, unary_cos)  {
    using ad_tensor::adten_t;
    using ad_tensor::vector;
    //
    // x, f
    vector<at::Tensor> x  = { torch::tensor( {2.0, 4.0} ) };
    vector<adten_t>    ax = adten_t::start_recording(x);
    vector<adten_t>    ay = { ax[0].cos() };
    ad_tensor::adfn_t  f  = adten_t::stop_recording(ay, "f");
    //
    // y
    vector<at::Tensor> v_all = f.forward_var(x);
    vector<at::Tensor> y     = f.get_range(v_all);
    EXPECT_TRUE( y[0].equal( x[0].cos() ) );
}
// END_CPP
