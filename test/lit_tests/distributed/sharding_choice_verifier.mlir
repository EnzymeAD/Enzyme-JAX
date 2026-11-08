// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics %s

// What the sharding choice attribute and its op attribute check without the
// operator. Each case is a malformed choice on an op, except the first two,
// which are well-formed and have no diagnostic.

// An axis of extent 1 is recorded as the single extent 1.
func.func @accepts_unit_axis(%a: tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] {distributed.sharding_choice = #distributed.sharding_choice<axes = [[1], [8], [8]], labels = [0], pieces = [[2, -1, 4, 0]], overlaps = []>} : (tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>>
  return %0 : tensor<1x8xcomplex<f32>>
}

// -----

// Two classes that each have a piece may overlap.
func.func @accepts_overlap_between_classes(%a: tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] {distributed.sharding_choice = #distributed.sharding_choice<axes = [[1], [8], [8]], labels = [0, 1], pieces = [[8, 0], [8, 1]], overlaps = [0, 1]>} : (tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>>
  return %0 : tensor<1x8xcomplex<f32>>
}

// -----

// An axis refined into no pieces would vanish and renumber the rest.
func.func @rejects_axes_empty(%a: tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>> {
  // expected-error@+1 {{must be a single extent 1 or extents of at least 2}}
  %0 = stablehlo.fft %a, type = FFT, length = [8] {distributed.sharding_choice = #distributed.sharding_choice<axes = [[]], labels = [], pieces = [], overlaps = []>} : (tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>>
  return %0 : tensor<1x8xcomplex<f32>>
}

// -----

// A split piece has extent of at least 2.
func.func @rejects_axes_split_with_unit_piece(%a: tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>> {
  // expected-error@+1 {{must be a single extent 1 or extents of at least 2}}
  %0 = stablehlo.fft %a, type = FFT, length = [8] {distributed.sharding_choice = #distributed.sharding_choice<axes = [[2, 1]], labels = [], pieces = [], overlaps = []>} : (tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>>
  return %0 : tensor<1x8xcomplex<f32>>
}

// -----

// Refinement multiplies the extents, which must fit an int64.
func.func @rejects_axes_product_overflow(%a: tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>> {
  // expected-error@+1 {{have a product that overflows}}
  %0 = stablehlo.fft %a, type = FFT, length = [8] {distributed.sharding_choice = #distributed.sharding_choice<axes = [[4294967296, 4294967296]], labels = [], pieces = [], overlaps = []>} : (tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>>
  return %0 : tensor<1x8xcomplex<f32>>
}

// -----

// Each label has exactly one pieces list.
func.func @rejects_label_without_pieces(%a: tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>> {
  // expected-error@+1 {{expected one pieces list per label}}
  %0 = stablehlo.fft %a, type = FFT, length = [8] {distributed.sharding_choice = #distributed.sharding_choice<axes = [[8]], labels = [0, 1], pieces = [[8, -1]], overlaps = []>} : (tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>>
  return %0 : tensor<1x8xcomplex<f32>>
}

// -----

// A label is a key axis index.
func.func @rejects_label_negative(%a: tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>> {
  // expected-error@+1 {{labels must not be negative}}
  %0 = stablehlo.fft %a, type = FFT, length = [8] {distributed.sharding_choice = #distributed.sharding_choice<axes = [[8]], labels = [-1], pieces = [[8, -1]], overlaps = []>} : (tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>>
  return %0 : tensor<1x8xcomplex<f32>>
}

// -----

// A key axis has one list of pieces.
func.func @rejects_label_duplicate(%a: tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>> {
  // expected-error@+1 {{labels must be distinct}}
  %0 = stablehlo.fft %a, type = FFT, length = [8] {distributed.sharding_choice = #distributed.sharding_choice<axes = [[8]], labels = [0, 0], pieces = [[8, -1], [8, -1]], overlaps = []>} : (tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>>
  return %0 : tensor<1x8xcomplex<f32>>
}

// -----

// Pieces are written as pairs.
func.func @rejects_pieces_odd_length(%a: tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>> {
  // expected-error@+1 {{must be (extent, class) pairs}}
  %0 = stablehlo.fft %a, type = FFT, length = [8] {distributed.sharding_choice = #distributed.sharding_choice<axes = [[8]], labels = [0], pieces = [[8]], overlaps = []>} : (tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>>
  return %0 : tensor<1x8xcomplex<f32>>
}

// -----

// A string drops extent-1 pieces.
func.func @rejects_piece_extent_one(%a: tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>> {
  // expected-error@+1 {{must have extent of at least 2}}
  %0 = stablehlo.fft %a, type = FFT, length = [8] {distributed.sharding_choice = #distributed.sharding_choice<axes = [[8]], labels = [0], pieces = [[1, -1]], overlaps = []>} : (tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>>
  return %0 : tensor<1x8xcomplex<f32>>
}

// -----

// Only -1 marks a local piece.
func.func @rejects_piece_class_below_local(%a: tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>> {
  // expected-error@+1 {{expected -1 (local) or a class number}}
  %0 = stablehlo.fft %a, type = FFT, length = [8] {distributed.sharding_choice = #distributed.sharding_choice<axes = [[8]], labels = [0], pieces = [[8, -2]], overlaps = []>} : (tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>>
  return %0 : tensor<1x8xcomplex<f32>>
}

// -----

// Classes number pieces in an unsigned range with reserved values.
func.func @rejects_piece_class_too_large(%a: tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>> {
  // expected-error@+1 {{expected -1 (local) or a class number}}
  %0 = stablehlo.fft %a, type = FFT, length = [8] {distributed.sharding_choice = #distributed.sharding_choice<axes = [[8]], labels = [0], pieces = [[8, 2147483647]], overlaps = []>} : (tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>>
  return %0 : tensor<1x8xcomplex<f32>>
}

// -----

// A label's extent is the product of its pieces and must fit an int64.
func.func @rejects_pieces_product_overflow(%a: tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>> {
  // expected-error@+1 {{have a product that overflows}}
  %0 = stablehlo.fft %a, type = FFT, length = [8] {distributed.sharding_choice = #distributed.sharding_choice<axes = [[8]], labels = [0], pieces = [[4294967296, -1, 4294967296, 0]], overlaps = []>} : (tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>>
  return %0 : tensor<1x8xcomplex<f32>>
}

// -----

// Pieces of one class are unioned, so they have one extent.
func.func @rejects_class_extents_differ(%a: tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>> {
  // expected-error@+1 {{classes must have one extent each}}
  %0 = stablehlo.fft %a, type = FFT, length = [8] {distributed.sharding_choice = #distributed.sharding_choice<axes = [[8]], labels = [0, 1], pieces = [[8, 0], [4, 0]], overlaps = []>} : (tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>>
  return %0 : tensor<1x8xcomplex<f32>>
}

// -----

// Pieces of one label are always distinct classes.
func.func @rejects_class_twice_in_label(%a: tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>> {
  // expected-error@+1 {{at most one piece per label}}
  %0 = stablehlo.fft %a, type = FFT, length = [8] {distributed.sharding_choice = #distributed.sharding_choice<axes = [[8]], labels = [0], pieces = [[2, 0, 2, 0]], overlaps = []>} : (tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>>
  return %0 : tensor<1x8xcomplex<f32>>
}

// -----

// Overlaps are written as pairs.
func.func @rejects_overlaps_odd_length(%a: tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>> {
  // expected-error@+1 {{overlaps must be pairs of classes}}
  %0 = stablehlo.fft %a, type = FFT, length = [8] {distributed.sharding_choice = #distributed.sharding_choice<axes = [[8]], labels = [0, 1], pieces = [[8, 0], [8, 1]], overlaps = [0]>} : (tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>>
  return %0 : tensor<1x8xcomplex<f32>>
}

// -----

// A class overlapping itself would be local.
func.func @rejects_overlap_of_class_with_itself(%a: tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>> {
  // expected-error@+1 {{overlaps must join two distinct classes}}
  %0 = stablehlo.fft %a, type = FFT, length = [8] {distributed.sharding_choice = #distributed.sharding_choice<axes = [[8]], labels = [0, 1], pieces = [[8, 0], [8, 1]], overlaps = [0, 0]>} : (tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>>
  return %0 : tensor<1x8xcomplex<f32>>
}

// -----

// An overlap names classes that have pieces.
func.func @rejects_overlap_with_missing_class(%a: tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>> {
  // expected-error@+1 {{overlaps must join two distinct classes}}
  %0 = stablehlo.fft %a, type = FFT, length = [8] {distributed.sharding_choice = #distributed.sharding_choice<axes = [[8]], labels = [0, 1], pieces = [[8, 0], [8, 1]], overlaps = [0, 5]>} : (tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>>
  return %0 : tensor<1x8xcomplex<f32>>
}

// -----

// The op attribute must be a sharding choice.
func.func @rejects_wrong_attribute_type(%a: tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>> {
  // expected-error@+1 {{expects 'distributed.sharding_choice' to be a #distributed.sharding_choice}}
  %0 = stablehlo.fft %a, type = FFT, length = [8] {distributed.sharding_choice = 1 : i64} : (tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>>
  return %0 : tensor<1x8xcomplex<f32>>
}
