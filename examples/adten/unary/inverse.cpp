// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
// SPDX-FileCopyrightText: Bradley M. Bell <bradbell@seanet.com>
// SPDX-FileContributor: 2026 Bradley M. Bell
// ----------------------------------------------------------------------------
/*
-------------------------------------------------------------------------------
{xrst_begin unary_inverse usr}
{xrst_spell
    cc
    inv
}

Example Matrix Inverse
######################

Inverse
*******
.. math::

    x & = \left( \begin{array}{cc}
        x_0 & x_1 \\
        x_2 & x_3
    \end{array} \right)
    \\
    \det(x) &= x_0 x_3 - x_1 x_2
    \\
    {\rm inv} (x) & =
    \frac{1}{ \det(x) } \left( \begin{array}{cc}
        x_3  & - x_1 \\
        - x_2 & x_0
    \end{array} \right)


Source Code
***********
{xrst_literal ,
    BEGIN_CPP, END_CPP
}

{xrst_end unary_inverse}
*/
// BEGIN_CPP
#include <gtest/gtest.h>
#include <ad_tensor/ad_tensor.hpp>
//
TEST(examples_adten, unary_inverse)  {
    using ad_tensor::adten_t;
    using ad_tensor::vector;
    //
    // options
    at::TensorOptions options = torch::TensorOptions().dtype(torch::kFloat64);
    //
    // v
    double x_0 = 1.0, x_1 = 2.0, x_2 = 3.0, x_3 = 4.0;
    vector<at::Tensor> x = {
        torch::tensor( {
            {x_0, x_1},
            {x_2, x_3}
        }, options )
    };
    //
    // det
    double det = x_0 * x_3 - x_1 * x_2;
    //
    at::Tensor inverse = torch::tensor( {
        {x_3, -x_1},
        {-x_2, x_0}
    }, options ) / det;
    //
    // f
    vector<adten_t>   ax = adten_t::start_recording(x);
    vector<adten_t>   ay = { ax[0].inverse() };
    ad_tensor::adfn_t f  = adten_t::stop_recording(ay, "f");
    //
    // y
    vector<at::Tensor> v_all = f.forward_var(x);
    vector<at::Tensor> y     = f.get_range(v_all);
    EXPECT_TRUE( y[0].allclose( inverse ) );
}
// END_CPP
