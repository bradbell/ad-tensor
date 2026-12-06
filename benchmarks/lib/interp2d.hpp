#pragma once
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
// SPDX-FileCopyrightText: Bradley M. Bell <bradbell@seanet.com>
// SPDX-FileContributor: 2026 Bradley M. Bell
// ----------------------------------------------------------------------------
#include <ad_tensor/ad_tensor.hpp>

at::Tensor interp2d(
    const ad_tensor::vector<at::Tensor>& x_value ,
    const ad_tensor::vector<at::Tensor>& x_grid  ,
    const at::Tensor&                    y_grid
);
ad_tensor::adten_t interp2d(
    const ad_tensor::vector<ad_tensor::adten_t>& x_value ,
    const ad_tensor::vector<ad_tensor::adten_t>& x_grid  ,
    const ad_tensor::adten_t&                    y_grid
);
