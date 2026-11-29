// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
// SPDX-FileCopyrightText: Bradley M. Bell <bradbell@seanet.com>
// SPDX-FileContributor: 2026 Bradley M. Bell
// ----------------------------------------------------------------------------
/*
{xrst_begin benchmarks_interp1d ben}
{xrst_spell
    hpp
}

One Dimensional Piecewise Linear Interpolation
##############################################

Include File
************
benchmarks/lib/interp1.hpp

Syntax
******
{xrst_code cpp}
    y_value = interp1d(x_value, x_grid, y_grid)
{xrst_code}

Prototype
*********
{xrst_literal ,
    BEGIN_INTERP1D_AT_TENSOR, END_INTERP1D_AT_TENSOR
    BEGIN_INTERP1D_ADTEN_T, END_INTERP1D_ADTEN_T
}

x_value
*******
is a tensor specifying the x values at which to evaluation the
piecewise linear interpolation.

x_grid
******
is a monotone increasing 1D tensor specifying the interpolation knots.
This vector must not be empty.

y_grid
******
has the same shape as x_grid and specifies the interpolation value
at the grid points.

y_value
*******
has the same shape as x_value and is the value of the interpolate
at the corresponding points.

If x_grid has length one, all of the elements of y_value are
equal to y_grid[0]. Otherwise,
let i_value be a valid x_value index and n_grid be the length of x_grid.

#.  If x_value[i_value] < x_grid[0], y_value[i_value] = y_grid[0]

#.  If x_value[i_value] > x_grid[n_grid-1], y_value[i_value] = y_grid[n_grid-1]

#.  Otherwise let i_grid be such that:

        x_grid[i_grid] <= x_value[i_value] <= x_grid[i_grid + 1]

    and define slope by

        slope = ( y_grid[i + 1] - y_grid[i] ) / ( x_grid[i + 1] - x_grid[i] )

    The value y_value[i_value] is

        y_grid[i_grid] + slope * (x_value[i_value] - x_grid[i_grid] )


{xrst_end benchmarks_interp1d}
*/
//
#include <gtest/gtest.h>
#include <ad_tensor/ad_tensor.hpp>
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
TensorType interp1d(
    const TensorType& x_value  ,
    const TensorType& x_grid   ,
    const TensorType& y_grid   ) {
    //
    assert( x_grid.dim() == 1 &&
        "interp1d: x_grid must be a 1D tensor"
    );
    assert( x_grid.sizes() == y_grid.sizes() &&
        "interp1d: x_grid and y_grid must have the same shape"
    );
    assert( x_grid.size(0) > 0 &&
        "interp1d: x_grid must has length greater than or equal 2"
    );
    if( x_grid.size(0) == 1 ) {
        c10::IntArrayRef shape = x_value.sizes();
        TensorType y_value = y_grid.expand(shape);
        return y_value;
    }
    //
    // n_grid_m1
    TensorType n_grid_m1 = TensorType( torch::tensor( x_grid.size(0) - 1 ) );
    //
    // zero, one
    TensorType zero = TensorType( torch::tensor( 0 ) );
    TensorType one  = TensorType( torch::tensor( 1 ) );
    //
    // grid_index
    bool out_int32   = false;
    bool right       = false;
    TensorType grid_index  = bucketize(x_value, x_grid, out_int32, right);
    //
    // grid_index_plus, grid_index_minus
    TensorType grid_index_plus  = grid_index.clamp(one, n_grid_m1);
    TensorType grid_index_minus = grid_index_plus - one;
    //
    // grid_plus, grid_minus
    TensorType grid_plus  = at_index(x_grid, {grid_index_plus} );
    TensorType grid_minus = at_index(x_grid, {grid_index_minus} );
    //
    // value_minus_grid
    TensorType value_minus_grid =
        (x_value - grid_minus) / (grid_plus - grid_minus);
    value_minus_grid = value_minus_grid.clamp(zero, one);
    //
    // grid_minus_value
    TensorType grid_minus_value =
        (grid_plus - x_value) / (grid_plus - grid_minus);
    grid_minus_value = grid_minus_value.clamp(zero, one);
    //
    // sum
    TensorType y_plus = at_index(y_grid, { grid_index_plus} );
    TensorType sum    = y_plus * value_minus_grid;
    //
    // sum
    TensorType y_minus = at_index(y_grid, { grid_index_minus} );
    sum               += y_minus * grid_minus_value;
    //
    return sum;
}
// BEGIN_INTERP1D_AT_TENSOR
at::Tensor interp1d(
    const at::Tensor& x_value ,
    const at::Tensor& x_grid  ,
    const at::Tensor& y_grid  )
{   // END_INTERP1D_AT_TENSOR
    return interp1d<at::Tensor>(x_value, x_grid, y_grid);
}
// BEGIN_INTERP1D_ADTEN_T
ad_tensor::adten_t interp1d(
    const ad_tensor::adten_t& x_value ,
    const ad_tensor::adten_t& x_grid  ,
    const ad_tensor::adten_t& y_grid  )
{   // END_INTERP1D_ADTEN_T
    return interp1d<ad_tensor::adten_t>(x_value, x_grid, y_grid);
}

// BEGIN_EXAMPLE
TEST(benchmarks_lib, interp1d) {
    //
    // adten
    using ad_tensor::adten_t;
    //
    // ax_grid, ay_grid, ax_value
    adten_t ax_grid    = adten_t( torch::tensor( {-2.0, 0.0, 2.0} ) );
    adten_t ay_grid    = adten_t( torch::tensor( {2.0, 0.0, 2.0} ) );
    adten_t ax_value   = adten_t( torch::tensor( {-0.5, 0.5} ) );
    //
    // ay_value
    adten_t ay_value = interp1d(ax_value, ax_grid, ay_grid);
    EXPECT_EQ( ay_value.sizes(), ax_value.sizes() );
    EXPECT_TRUE( ay_value.at_ten().equal( torch::tensor( {0.5, 0.5} ) ) );
    //
    // x_grid, y_grid, x_value
    at::Tensor x_grid  = torch::tensor( {0.0} );
    at::Tensor y_grid  = torch::tensor( {6.0} );
    at::Tensor x_value = torch::tensor( {1.0, 2.0, 3.0} );
    //
    // y_value
    at::Tensor y_value = interp1d(x_value, x_grid, y_grid);
    EXPECT_EQ( y_value.sizes(), x_value.sizes() );
    EXPECT_TRUE( y_value.equal( torch::tensor( {6.0, 6.0, 6.0} ) ) );
}
