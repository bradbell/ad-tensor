// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
// SPDX-FileCopyrightText: Bradley M. Bell <bradbell@seanet.com>
// SPDX-FileContributor: 2026 Bradley M. Bell
// ----------------------------------------------------------------------------
/*
{xrst_begin interp2d ben}
{xrst_spell
    hpp
    interpolant
}

Two Dimensional Piecewise Bilinear Interpolation
################################################

Include File
************
benchmarks/lib/interp2.hpp

Syntax
******
::

    y_value = interp2d(x_value, x_grid, y_grid)


Prototype
*********
{xrst_literal ,
    BEGIN_INTERP2D_AT_TENSOR, END_INTERP2D_AT_TENSOR
    BEGIN_INTERP2D_ADTEN_T, END_INTERP2D_ADTEN_T
}

x_value
*******
specifies the x values at which to evaluate the
piecewise bilinear interpolation.
This vector has size two and each of it's tensors is 1D
and has the same size.
We use n_interpolate for that size; i.e., for k = 0, 1
::

    n_interpolate = x_value[k].size(0)

x_grid
******
is a vector, with size 2,
of monotone increasing 1D tensors specifying the interpolation
knots for the corresponding dimension.
We use n_grid for the number of knots in each dimension; i.e., for k = 0, 1
::

    n_grid[k] = x_grid[k].size(0)

y_grid
******
is a tensor with shape ``{ n_grid[0] , n_grid[1] }``
specifying the value of the interpolating function y = f(x)
at the knots; i.e.,
::

    for i = 0, ..., n_grid[0]-1
        for j = 0, ..., n_grid[1]-1
            y_grid[i, j] = f( x_grid[0][i], x_grid[1][j] )

y_value
*******
is a 1D tensor with size n_interpolate containing the y values
corresponding to the interpolant; i.e.,
::

    for ell = 0, ..., n_interpolate - 1
        y_value[ell] = f( x_value[0][ell], x_value[1][ell] )

Let ell be a valid index for x_value and y_value.

#.  For k = 0, 1 define
    ::

        x_clamp[k] = x_value[k].clamp( x_grid[k][0], x_grid[k][ n_grid[k] - 1 )


#.  let i and j be such that
    ::

        x_grid[0][i] <= x_clamp[0][ell] <= x_grid[0][i+1]
        x_grid[1][j] <= x_clamp[1][ell] <= x_grid[1][j+1]

    Then
    ::

        y_value[ell] = g( x_clamp[0][ell] , x_clamp[1][ell] )

    where g(x) is the bilinear function that satisfies the following conditions
    ::

        f( x_grid[0][i],   x_grid[1][j] )   = y_grid[i,   j]
        f( x_grid[0][i],   x_grid[1][j+1] ) = y_grid[i,   j+1]
        f( x_grid[0][i+1], x_grid[1][j] )   = y_grid[i+1, j]
        f( x_grid[0][i+1], x_grid[1][j+1] ) = y_grid[i+1, j+1]

Example
*******
{xrst_literal ,
    BEGIN_EXAMPLE, END_EXAMPLE
}

{xrst_end interp2d}
*/
//
#include <gtest/gtest.h>
#include <ad_tensor/ad_tensor.hpp>
#include "interp1d.hpp"
//
namespace {
    //
    // adten_t, vector
    using ad_tensor::adten_t;
    using ad_tensor::vector;
    //
    // index
    adten_t at_index(
        const adten_t&         input     ,
        const vector<adten_t>& index_vec ) {
        return input.index(index_vec);
    }
    at::Tensor at_index(
        const at::Tensor&         input     ,
        const vector<at::Tensor>& index_vec ) {
        vector<at::indexing::TensorIndex> at_index_vec;
        for( const at::Tensor& index : index_vec ) {
            at_index_vec.push_back( index );
        }
        return input.index( at_index_vec );
    }
}
//
template <class TensorType>
TensorType interp2d(
    const TensorType&         x_value  ,
    const vector<TensorType>& x_grid   ,
    const TensorType&         y_grid   ) {
    //
    // x_value
    assert( x_value.dim() == 2 );
    assert( x_value.size(0) == 2 );
    //
    // x_grid, y_grid
    assert( x_grid.size() == 2 );
    assert( y_grid.dim() == 2 );
    for(size_t k = 0; k < 2; ++k) {
        assert( x_grid[k].dim() == 1 );
        assert( y_grid.size(k) == x_grid[k].size(0) );
    }
    //
    // x
    vector<TensorType> x(2);
    int64_t dim   = 0;
    int64_t n_col = x_value.size(1);
    x[0] = x_value.slice(dim, 0, 1).view( {n_col} ); // row 0
    x[1] = x_value.slice(dim, 1, 2).view( {n_col} ); // row 1
    //
    // zero, one
    TensorType zero = TensorType( torch::tensor( 0 ) );
    TensorType one  = TensorType( torch::tensor( 1 ) );
    //
    // grid_index_plus, grid_index_minus
    vector<TensorType> grid_index_plus(2), grid_index_minus(2);
    //
    // grid_minux_value, value_minus_grid
    vector<TensorType> grid_minus_value(2), value_minus_grid(2);
    //
    // k
    for(size_t k = 0; k < 2; ++k ) {
        assert( x_grid[k].dim() == 1 && x_grid[k].size(0) > 0 &&
        "interp2d: x_grid[k] must be a non-empty 1D tensor"
        );
        //
        // n
        int64_t n = x_grid[k].size(0);
        if( n == 1 && k == 0) {
            int64_t n1 = x_grid[1].size(0);
            TensorType y_value =
                interp1d(x[1], x_grid[1], y_grid.view( {n1} ) );
            return y_value.view( {1, n1} );
        }
        if( n == 1 && k == 1) {
            int64_t n0 = x_grid[0].size(0);
            TensorType y_value =
                interp1d(x[0], x_grid[0], y_grid.view( {n0} ) );
            return y_value.view( {n0, 1} );
        }
        //
        // n_m1
        TensorType n_m1 = TensorType( torch::tensor( n - 1 ) );
        //
        // grid_index
        bool out_int32   = false;
        bool right       = false;
        TensorType grid_index =
            bucketize(x[k], x_grid[k], out_int32, right);
        //
        // grid_index_plus
        grid_index_plus[k]  = grid_index.clamp(one, n_m1);
        //
        // grid_index_minus
        grid_index_minus[k] = grid_index_plus[k] - one;
        //
        // grid_plus, grid_minus
        TensorType grid_plus  = at_index(x_grid[k], { grid_index_plus[k] } );
        TensorType grid_minus = at_index(x_grid[k], { grid_index_minus[k] } );
        //
        // value_minus_grid, grid_minus_value
        value_minus_grid[k] =
            ( x[k] - grid_minus ) / ( grid_plus - grid_minus );
        value_minus_grid[k] = value_minus_grid[k].clamp(zero, one);
        grid_minus_value[k] =
            ( grid_plus - x[k] ) / ( grid_plus - grid_minus );
        grid_minus_value[k] = grid_minus_value[k].clamp(zero, one);
    }
    //
    // index_vec
    vector<TensorType> index_vec(2);
    //
    // index_vec, sum
    index_vec[0] = { grid_index_plus[0] };
    index_vec[1] = { grid_index_plus[1] };
    TensorType y_plus_plus = at_index(y_grid, index_vec);
    TensorType sum = y_plus_plus * value_minus_grid[0] * value_minus_grid[1];
    //
    // index_vec, sum
    index_vec[1] = { grid_index_minus[1] };
    TensorType y_plus_minus = at_index(y_grid, index_vec);
    sum += y_plus_minus * value_minus_grid[0] * grid_minus_value[1];
    //
    // index_vec, sum
    index_vec[0] = { grid_index_minus[0] };
    TensorType y_minus_minus = at_index(y_grid, index_vec);
    sum += y_minus_minus * grid_minus_value[0] * grid_minus_value[1];
    //
    // index_vec, sum
    index_vec[1] = { grid_index_plus[1] };
    TensorType y_minus_plus = at_index(y_grid, index_vec);
    sum += y_minus_plus * grid_minus_value[0] * value_minus_grid[1];
    //
    return sum;
}
// BEGIN_INTERP2D_AT_TENSOR
at::Tensor interp2d(
    const at::Tensor&         x_value ,
    const vector<at::Tensor>& x_grid  ,
    const at::Tensor&         y_grid  )
{   // END_INTERP2D_AT_TENSOR
    return interp2d<at::Tensor>(x_value, x_grid, y_grid);
}
// BEGIN_INTERP2D_ADTEN_T
ad_tensor::adten_t interp2d(
    const ad_tensor::adten_t&         x_value ,
    const vector<ad_tensor::adten_t>& x_grid  ,
    const ad_tensor::adten_t&         y_grid  )
{   // END_INTERP2D_ADTEN_T
    return interp2d<ad_tensor::adten_t>(x_value, x_grid, y_grid);
}
//
// BEGIN_EXAMPLE
TEST(benchmarks_lib, interp2d_example) {
    //
    // y_fun
    // This function is bilinear for 1.0 <= x0
    auto y_fun = [](float x0, float x1) {
        if( x0 < 1.0f ) {
            return 0.0f;
        }
        return x0 * x1 + x0 - x1 + 1.0f;
    };
    //
    // x_grid, y_grid
    vector<at::Tensor> x_grid = {
        torch::tensor( {0.0, 1.0, 4.0} ),
        torch::tensor( {-4.0, 4.0} )
    };
    //
    at::Tensor y_grid =  torch::tensor( {
        { y_fun(0.0, -4.0), y_fun(0.0, 4.0) },
        { y_fun(1.0, -4.0), y_fun(1.0, 4.0) },
        { y_fun(4.0, -4.0), y_fun(4.0, 4.0) },
    } );
    //
    // x_value
    at::Tensor x_value = torch::tensor( {
        { 1.0, 3.0, 5.0 },
        { 2.0, 4.0, 5.0 }
    } );
    //
    // ay_value
    at::Tensor y_value = interp2d(x_value, x_grid, y_grid);
    at::Tensor check   = torch::tensor({
        y_fun(1.0, 2.0), y_fun(3.0, 4.0), y_fun(4.0, 4.0)
    });
    EXPECT_EQ( y_value.dim(), 1 );
    EXPECT_TRUE( y_value.allclose( check ) );
}
// END_EXAMPLE
//
TEST(benchmarks_lib, interp2d_test) {
    //
    // x_grid
    vector<at::Tensor> x_grid = {
        torch::tensor( {0.0, 1.0, 2.0} ),
        torch::tensor( {3.0, 4.0, 5.0} )
    };
    //
    // y_grid
    // y_grid[i, j] = x_grid[0][i] * x_grid[1][j]
    at::Tensor y_grid = torch::tensor( {
        {0.0, 0.0,  0.0},
        {3.0, 4.0,  5.0},
        {6.0, 8.0, 10.0},
    } );
    //
    // x_value
    at::Tensor x_value = torch::tensor( {
        {0.25,  .75},
        {3.25, 3.75},
    } );
    //
    // y_check
    double check_0 = (
        y_grid[0][0] * .75 * .75 + y_grid[0][1] * .75 * .25 +
        y_grid[1][0] * .25 * .75 + y_grid[1][1] * .25 * .25
    ).item<double>();
    double check_1 = (
        y_grid[0][0] * .25 * .25 + y_grid[0][1] * .25 * .75 +
        y_grid[1][0] * .75 * .25 + y_grid[1][1] * .75 * .75
    ).item<double>();
    at::Tensor y_check = torch::tensor( {check_0, check_1} );
    //
    // v
    vector<at::Tensor> v = { y_grid };
    //
    // f
    vector<adten_t> av      = ad_tensor::adten_t::start_recording(v);
    adten_t ay_grid         = av[0];
    vector<adten_t> ax_grid = { adten_t(x_grid[0]), adten_t(x_grid[1]) };
    adten_t ax_value        = adten_t(x_value);
    adten_t ay_value        = interp2d(ax_value, ax_grid, ay_grid);
    vector<adten_t> ar      = { ay_value };
    ad_tensor::adfn_t f     = ad_tensor::adten_t::stop_recording(ar, "f");
    //
    // y_value
    vector<at::Tensor> v_all   = f.forward_var(v);
    vector<at::Tensor> r       = f.get_range(v_all);
    const at::Tensor&  y_value = r[0];
    EXPECT_TRUE( y_value.allclose( y_check ) );
    //
    // dy_value
    at::Tensor dy_grid = torch::tensor( {
        {1.0, 2.0, 3.0},
        {4.0, 5.0, 6.0},
        {7.0, 8.0, 9.0},
    } );
    vector<at::Tensor> dv       = { dy_grid };
    vector<at::Tensor> dr       = f.forward_der(dv, v_all);
    at::Tensor         dy_value = dr[0];
    check_0 = 1.0 * .75 * .75 + 2.0 * .75 * .25
            + 4.0 * .25 * .75 + 5.0 * .25 * .25;
    check_1 = 1.0 * .25 * .25 + 2.0 * .25 * .75
            + 4.0 * .75 * .25 + 5.0 * .75 * .75;
    at::Tensor dy_check = torch::tensor( {check_0, check_1} );
    EXPECT_TRUE( dy_value.allclose( dy_check ) );
    /*
    TODO: need accumulate option on index_put for reverse mode index to work
    //
    // dy_grid
    dy_value   = torch::tensor( {1.0, 2.0} );
    dr         = { dy_value };
    dv         = f.reverse_der(dr, v_all);
    dy_grid    = dv[0];
    double check_00 = 1.0 * .75 * .75 + 2.0 * .25 * .25;
    double check_01 = 1.0 * .75 * .25 + 2.0 * .25 * .75;
    double check_10 = 1.0 * .25 * .75 + 2.0 * .75 * .25;
    double check_11 = 1.0 * .25 * .25 + 2.0 * .75 * .75;
    dy_check = torch::tensor( {
        {check_00, check_01, 0.0},
        {check_10, check_11, 0.0},
        {0.0,      0.0,      0.0}
    } );
    std::cout << "dy_grid = \n" << dy_grid << "\n";
    std::cout << "dy_check = \n" << dy_check << "\n";
    EXPECT_TRUE( dy_grid.allclose( dy_check ) );
    */
}
