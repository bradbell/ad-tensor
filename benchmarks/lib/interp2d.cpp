// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
// SPDX-FileCopyrightText: Bradley M. Bell <bradbell@seanet.com>
// SPDX-FileContributor: 2026 Bradley M. Bell
// ----------------------------------------------------------------------------
/*
{xrst_begin benchmarks_interp2d ben}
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
{xrst_code cpp}
    y_value = interp1d(x_value, x_grid, y_grid)
{xrst_code}

Prototype
*********
{xrst_literal ,
    BEGIN_INTERP2D_AT_TENSOR, END_INTERP2D_AT_TENSOR
    BEGIN_INTERP2D_ADTEN_T, END_INTERP2D_ADTEN_T
}

x_value
*******
is a vector, with size 2,
of 1D tensors specifying the x values at which to evaluate the
piecewise bilinear interpolation.
This vector has size two each of it's 1D tensors has the same size.
We use n_interpolate for that size; i.e.,
{xrst_code cpp}
    n_interpolate = x_value[i].size(0)
{xrst_code}

x_grid
******
is a vector, with size 2,
of monotone increasing 1D tensors specifying the interpolation
knots for the corresponding dimension.
We use n_grid for the number of knots in each dimension; i.e.,
{xrst_code cpp}
    n_grid[i] = x_grid[i].size(0)
{xrst_code}

y_grid
******
is a tensor with shape {n_grid[0], n_grid[1]}
specifying the value of the interpolating function y = f(x)
at the knots; i.e., for i = 0, ..., n_grid[0]-1 and j = 0, ..., n_grid[1]-1
{xrst_code cpp}
    y_grid[i, j] = f( x_grid[0], x_grid[1] )
{xrst_code}

y_value
*******
is a 1D tensor with size n_interpolate containing the y values
corresponding to the interpolant; i.e. for ell = 0, ..., n_interpolate - 1
{xrst_code cpp}
    y_value[ell] = f( x_value[0][ell], x_value[1][ell] )
{xrst_code}

If n_grid[0] is one,
{xrst_code cpp}
    y_value = interp1d(x_value[1], x_grid[1], y_grid[0,:] )
{xrst_code}

If n_grid is one,
{xrst_code cpp}
    y_value = interp1d(x_value[0], x_grid[0], z_grid[:,0] )
{xrst_code}

Otherwise,
let i_value be a valid index for x_value and y_value.

#.  For k = 0, 1 define
    {xrst_code cpp}
    x_clamp[k] = x_value[k].clamp( x_grid[k][0], x_grid[k][ n_grid[k] - 1 )
    {xrst_code}

#.  let i and j be such that:
    {xrst_code cpp}
    x_grid[0][i] <= x_clamp[0][i_value] <= x_grid[0][i+1]
    x_grid[1][j] <= x_clamp[1][i_value] <= x_grid[1][j+1]
    {xrst_code}
    Then

        y_value[i_value] = f( x_clamp[0][i_value] , x_clamp[1][i_value] )

    where f(x) is the bilinear function that satisfies the
    following conditions
    {xrst_code cpp}
    f( x_grid[0][i],   x_grid[1][j] )   = y_grid[i, j]
    f( x_grid[0][i],   x_grid[1][j+1] ) = y_grid[i, j+1]
    f( x_grid[0][i+1], x_grid[1][j] )   = y_grid[i+1, j]
    f( x_grid[0][i+1], x_grid[1][j+1] ) = y_grid[i+1, j+1]
    {xrst_code}

{xrst_end benchmarks_interp2d}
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
    const vector<TensorType>& x_value  ,
    const vector<TensorType>& x_grid   ,
    const TensorType&         y_grid   ) {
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
                interp1d(x_value[1], x_grid[1], y_grid.view( {n1} ) );
            return y_value.view( {1, n1} );
        }
        if( n == 1 && k == 1) {
            int64_t n0 = x_grid[0].size(0);
            TensorType y_value =
                interp1d(x_value[0], x_grid[0], y_grid.view( {n0} ) );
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
            bucketize(x_value[k], x_grid[k], out_int32, right);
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
            ( x_value[k] - grid_minus ) / ( grid_plus - grid_minus );
        value_minus_grid[k] = value_minus_grid[k].clamp(zero, one);
        grid_minus_value[k] =
            ( grid_plus - x_value[k] ) / ( grid_plus - grid_minus );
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
    const vector<at::Tensor>& x_value ,
    const vector<at::Tensor>& x_grid  ,
    const at::Tensor&         y_grid  )
{   // END_INTERP2D_AT_TENSOR
    return interp2d<at::Tensor>(x_value, x_grid, y_grid);
}
// BEGIN_INTERP2D_ADTEN_T
ad_tensor::adten_t interp2d(
    const vector<ad_tensor::adten_t>& x_value ,
    const vector<ad_tensor::adten_t>& x_grid  ,
    const ad_tensor::adten_t&         y_grid  )
{   // END_INTERP2D_ADTEN_T
    return interp2d<ad_tensor::adten_t>(x_value, x_grid, y_grid);
}
// BEGIN_EXAMPLE
TEST(benchmarks_lib, interp2d) {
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
    vector<at::Tensor> x_value = {
        torch::tensor( { 1.0, 3.0, 5.0 } ),
        torch::tensor( { 2.0, 4.0, 5.0 } )
    };
    //
    // ay_value
    at::Tensor y_value = interp2d(x_value, x_grid, y_grid);
    at::Tensor check   = torch::tensor({
        y_fun(1.0, 2.0), y_fun(3.0, 4.0), y_fun(4.0, 4.0)
    });
    EXPECT_EQ( y_value.dim(), 1 );
    EXPECT_TRUE( y_value.allclose( check ) );
}
