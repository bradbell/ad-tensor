// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
// SPDX-FileCopyrightText: Bradley M. Bell <bradbell@seanet.com>
// SPDX-FileContributor: 2026 Bradley M. Bell
// ----------------------------------------------------------------------------
/*
{xrst_begin line_search usr}
{xrst_spell
    hpp
    eval
}

A Vector of Tensor Line Search Utility
######################################

Include File
************
examples/lib/line_search.hpp

Syntax
******
::

    auto [loss_out, step_out, n_eval, quadratic] = line_search(
        loss, start, direction, loss_in, step_in, max_bracket
    )

Prototype
*********
{xrst_literal ,
    BEGIN_LINE_SEARCH, END_LINE_SEARCH
}

Purpose
*******
Perform an inexact line search for a minimizer of
::

    g(step) = loss( start + step * direction)

that is exact when g is quadratic and positive definite.

vector
******
{xrst_literal ,
    BEGIN_VECTOR, END_VECTOR
}

loss
****
is the loss function we are optimizing along the specified direction.

start
*****
is the starting point for the line search.

direction
*********
is the direction for the line search.
This must be a descent direction; i.e., its inner product with the gradient
must be negative.

loss_in
*******
is the value of the loss function at the start point.

step_in
*******
is the initial step size.

max_bracket
***********
is the maximum number of evaluations of loss to use when trying
to bracket the minimum.

loss_out
********
is the value of the loss at the approximate minimizer.

step_out
********
is the step corresponding to the approximate minimizer.
If step_out is zero, perhaps max_bracket should be larger,
step_in should be smaller, or direction is not a descent direction.

n_eval
******
is the number of function evaluations used.

quadratic
*********
if true, the minimizer of the quadratic approximation
was chosen for the step
(it had a lower function value than the surrounding points.)

Theory
******
Suppose that :math:`f : \mathbf(R) \rightarrow \mathbf{R}`
and we have the values
:math:`f_0 = f(0)` , :math:`f_1 = f(1)` and :math:`f_3 = f(3)`  .
Further suppose :math:`f_0 > f_1` and :math:`f_3 > f_1` .
The quadratic approximation to f that interpolates these points is

.. math::

    q(s)
        & = \dfrac{(1 - s) (3 - s)}{3} f_0
        ~ + ~ \dfrac{s (3 - s)}{2}  f_1
        ~ + ~ \dfrac{s (s - 1)}{6}  f_3
    \\
    6 q(s)
        & = 2 (1 - s) (3 - s) f_0
        ~ + ~ 3 s (3 - s) f_1
        ~ + ~ s (s - 1) f_3
    \\
    6 q(s)
        & = 6 f_0
        ~ + ~ [ - 8 f_0 + 9 f_1 - f_3 ] s
        ~ + ~ [ 2 f_0  - 3 f_1 + f_3 ] s^2
    \\
    6 q^{(1)} (s)
        & = [ - 8 f_0 + 9 f_1 - f_3 ] ~ + ~ 2 [ 2 f_0  - 3 f_1 + f_3 ] s
    \\
    6 q^{(2)} (s) & = 2 [ 2 f_0  - 3 f_1 + f_3 ]

It follows that :math:`q^{(2)} (s) > 0` .
Solving for :math:`q^{(1)} ( \hat{s} ) = 0` ,
we obtain the minimizer of the quadratic approximation for f

.. math::

    \hat{s} = \dfrac{
        8 f_0 - 9 f_1 + f_3 } {
        4 f_0  - 6 f_1 + 2 f_3
    }

{xrst_end line_search}
*/
#include <gtest/gtest.h>
#include <ad_tensor/ad_tensor.hpp>

namespace {
    // BEGIN_VECTOR
    using ad_tensor::vector;
    // END_VECTOR
    //
    //
    // domain
    vector<at::Tensor> domain(
        const vector<at::Tensor>& start     ,
        const vector<at::Tensor>& direction ,
        double                    step      ) {
        vector<at::Tensor> x( start.size() );
        for(size_t i = 0; i < x.size(); ++i) {
            at::Tensor step_ten = torch::tensor(step).type_as(start[0]);
            x[i] = start[i] + step_ten * direction[i];
        }
        return x;
    }
}

// BEGIN_LINE_SEARCH
std::tuple<double, double, size_t, bool> line_search(
    std::function< double(const vector<at::Tensor>&) >  loss         ,
    const vector<at::Tensor>&                           start        ,
    const vector<at::Tensor>&                           direction    ,
    double                                              loss_in      ,
    double                                              step_in      ,
    size_t                                              max_bracket  )
{
#ifndef NDEBUG
    assert( loss_in == loss( start ) );
    assert( step_in > 0.0 );
    //
    at::ScalarType dtype = start[0].scalar_type();
    assert( start.size() == direction.size() );
    for(size_t i = 0; i < start.size(); ++i) {
        assert( start[i].sizes() == direction[i].sizes() );
        assert( start[i].scalar_type()     == dtype );
        assert( direction[i].scalar_type() == dtype );
    }
#endif
    // END_LINE_SEARCH
    //
    // n_eval
    size_t n_eval = 0;
    //
    //
    // step, h, f0, quadratic
    double step      = 0.0;
    double h         = step_in;
    double f0        = loss_in;
    bool   quadratic = false;
    //
    // x, f1, n_eval
    vector<at::Tensor> x;
    x = domain(start, direction, step + h);
    double f1 = loss(x);
    ++n_eval;
    //
    // step, h, f0, f1, f3, n_eval
    double f3;
    if( f1 >= f0 ) {
        f3 = f1;
        x  = domain(start, direction, step + h / 3.0);
        f1 = loss(x);
        ++n_eval;
        while( f1 > f0 ) {
            if( n_eval == max_bracket ) {
                return std::tuple<double, double, size_t, bool>
                    (loss_in, step, n_eval, quadratic);
            }
            f3 = f1;
            h  = h / 3.0;
            x  = domain(start, direction, step + h);
            f1 = loss(x);
            ++n_eval;
        }
    } else {
        x  = domain(start, direction, step + 3.0 * h);
        f3 = loss(x);
        ++n_eval;
        while( f1 >= f3 ) {
            if( n_eval == max_bracket ) {
                step = step + h;
                return std::tuple<double, double, size_t, bool>
                    (f1, step, n_eval, quadratic);
            }
            f0     = f1;
            f1     = f3;
            step   = step + h;
            h      = h * 2.0;
            x      = domain(start, direction, step + 3.0 * h);
            f3 = loss(x);
            ++n_eval;
        }
    }
    // f1 < f0, f1 < f3
    // f0 = loss(start + step * direction)
    // f1 = loss(start + (step + h) * direction)
    // f3 = loss(start + (step + 3 * h) * direction)
    //
    // h_hat
    double num = 8.0 * f0 - 9.0 * f1 + f3;
    double den = 4.0 * f0  - 6.0 * f1 + 2.0 * f3;
    if( den <= 0.0 ) {
        step = step + h;
        return std::tuple<double, double, size_t, bool>
            (f1, step, n_eval, quadratic);
    }
    if( num / den  > 3.0 ) {
        step = step + h;
        return std::tuple<double, double, size_t, bool>
            (f1, step, n_eval, quadratic);
    }
    double h_hat = h * num / den;
    //
    // f_hat
    x = domain(start, direction, step + h_hat);
    double f_hat = loss(x);
    ++n_eval;
    //
    if( f_hat > f1 ) {
        step = step + h;
        return std::tuple<double, double, size_t, bool>
            (f1, step, n_eval, quadratic);
    }
    step      = step + h_hat;
    quadratic = true;
    return std::tuple<double, double, size_t, bool>
            (f_hat, step, n_eval, quadratic);
}

// BEGIN_EXAMPLE
namespace {
    // loss
    double loss(const vector<at::Tensor> arg) {
        double sumsq =  (arg[0] * arg[0] ).sum().item<double>();
        return sumsq;
    }
}
TEST(examples_app, line_search) {
    //
    // options
    auto options = torch::TensorOptions().dtype(torch::kFloat64);
    //
    // start, direction, loss_in, step_in, max_bracket
    vector<at::Tensor> start        = { torch::tensor({10.0, 10.0}, options )};
    vector<at::Tensor> direction    = { torch::tensor({-1.0, -1.0}, options )};
    double             loss_in      = loss(start);
    double             step_in      = 1.0;
    size_t             max_bracket  = 5;
    //
    // check, rtol, atol
    at::Tensor check = torch::tensor( {0.0, 0.0}, options );
    double rtol = 1e-06;
    double atol = 1e-06;
    {   // x
        auto [ loss_out, step_out, n_eval, quadratic ] = line_search(
            loss, start, direction, loss_in, step_in, max_bracket
        );
        vector<at::Tensor> x = domain(start, direction, step_out);
        EXPECT_TRUE( x[0].allclose(check, rtol, atol) );
    }
    {   // direction, x
        direction = { torch::tensor({-100.0, -100.0}, options )};
        auto [ loss_out, step_out, n_eval, quadratic ] = line_search(
            loss, start, direction, loss_in, step_in, max_bracket
        );
        vector<at::Tensor> x = domain(start, direction, step_out);
        EXPECT_TRUE( x[0].allclose(check, rtol, atol) );
    }
}
// END_EXAMPLE
