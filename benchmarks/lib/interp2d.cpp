// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
// SPDX-FileCopyrightText: Bradley M. Bell <bradbell@seanet.com>
// SPDX-FileContributor: 2026 Bradley M. Bell
// SPDX-FileContributor: 2026 Garland Culbreth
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

    y_value = interp1d(x_value, x_grid, y_grid)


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

Let i_value be a valid index for x_value and y_value.

#.  For k = 0, 1 define
    ::

        x_clamp[k] = x_value[k].clamp( x_grid[k][0], x_grid[k][ n_grid[k] - 1 )


#.  let i and j be such that
    ::

        x_grid[0][i] <= x_clamp[0][i_value] <= x_grid[0][i+1]
        x_grid[1][j] <= x_clamp[1][i_value] <= x_grid[1][j+1]

    Then
    ::

        y_value[i_value] = g( x_clamp[0][i_value] , x_clamp[1][i_value] )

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
            return y_value;
        }
        if( n == 1 && k == 1) {
            int64_t n0 = x_grid[0].size(0);
            TensorType y_value =
                interp1d(x_value[0], x_grid[0], y_grid.view( {n0} ) );
            return y_value;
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
//
// single knot in dimension 0
TEST(benchmarks_lib, interp2d_single_knot_0) {
    //
    // x_grid, y_grid
    // y = 3 + x1 / 2
    vector<at::Tensor> x_grid = {
        torch::tensor( {1.0} ),
        torch::tensor( {-4.0, 4.0} )
    };
    at::Tensor y_grid = torch::tensor( {1.0, 5.0} ).view( {1, 2} );
    //
    // x_value
    // n_interpolate = 3 is different from n_grid[1] = 2
    vector<at::Tensor> x_value = {
        torch::tensor( { 0.0, 1.0, 2.0 } ),
        torch::tensor( { -5.0, 0.0, 4.0 } )
    };
    //
    // y_value
    at::Tensor y_value = interp2d(x_value, x_grid, y_grid);
    at::Tensor check   = torch::tensor( {1.0, 3.0, 5.0} );
    EXPECT_EQ( y_value.dim(), 1 );
    EXPECT_TRUE( y_value.allclose( check ) );
}
//
// single knot in dimension 1
TEST(benchmarks_lib, interp2d_single_knot_1) {
    //
    // x_grid, y_grid
    // y = 2 * x0
    vector<at::Tensor> x_grid = {
        torch::tensor( {0.0, 1.0, 4.0} ),
        torch::tensor( {2.0} )
    };
    at::Tensor y_grid = torch::tensor( {0.0, 2.0, 8.0} ).view( {3, 1} );
    //
    // x_value
    // n_interpolate = 2 is different from n_grid[0] = 3
    vector<at::Tensor> x_value = {
        torch::tensor( { 0.5, 2.5 } ),
        torch::tensor( { 7.0, -1.0 } )
    };
    //
    // y_value
    at::Tensor y_value = interp2d(x_value, x_grid, y_grid);
    at::Tensor check   = torch::tensor( {1.0, 5.0} );
    EXPECT_EQ( y_value.dim(), 1 );
    EXPECT_TRUE( y_value.allclose( check ) );
}
// END_EXAMPLE
