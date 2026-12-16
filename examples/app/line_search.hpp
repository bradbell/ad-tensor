#pragma once
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
// SPDX-FileCopyrightText: Bradley M. Bell <bradbell@seanet.com>
// SPDX-FileContributor: 2026 Bradley M. Bell
// ----------------------------------------------------------------------------
#include <ad_tensor/ad_tensor.hpp>
//
// line_search
std::tuple<double, double, size_t, bool> line_search(
    std::function< double(const ad_tensor::vector<at::Tensor>&) >  loss      ,
    const ad_tensor::vector<at::Tensor>&                           start     ,
    const ad_tensor::vector<at::Tensor>&                           direction ,
    double                                                         loss_in   ,
    double                                                         step_in   ,
    size_t                                                         max_eval
);
