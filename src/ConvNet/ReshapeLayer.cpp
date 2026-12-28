#include "LayerBase.h"


namespace ConvNet {

// Flatten: present the incoming volume as a single flat dimension (1 x 1 x w*h*d).
// Elements keep their linear order, so downstream FullyConn layers see the same
// numbers they would flatten internally.

void LayerBase::InitFlatten(int input_width, int input_height, int input_depth) {
	output_depth = input_width * input_height * input_depth;
	output_width = 1;
	output_height = 1;
}

Volume& LayerBase::ForwardFlatten(Volume& input, bool is_training) {
	input_activation = &input;

	if (output_activation.GetLength() != input.GetLength())
		output_activation.Init(output_width, output_height, output_depth, 0.0);

	Volume& output = output_activation;

	int length = input.GetLength();
	for (int i = 0; i < length; i++) {
		output.Set(i, input.Get(i));
	}

	return output_activation;
}

void LayerBase::BackwardFlatten() {
	Volume& input = *input_activation; // we need to set dw of this
	int length = input.GetLength();

	input.ZeroGradients(); // zero out gradient wrt data

	for (int i = 0; i < length; i++) {
		input.SetGradient(i, output_activation.GetGradient(i));
	}
}

String LayerBase::ToStringFlatten() const {
	return Format("Flatten: %dx%dx%d -> %dx%dx%d",
		input_width, input_height, input_depth,
		output_width, output_height, output_depth);
}


// Unflatten: reshape a flat vector back into a spatial volume, e.g. between a
// FullyConn generator head and a Deconv stack. The target spatial size comes
// from configuration and reuses the convolution width/height fields; the depth
// is derived so that the element count is preserved.

void LayerBase::InitUnflatten(int input_width, int input_height, int input_depth) {
	int count = input_width * input_height * input_depth;

	if (width <= 0 || height <= 0 || count % (width * height) != 0)
		throw ArgumentException(Format("Unflatten: %d elements cannot form a %dx%d volume", count, width, height));

	output_width = width;
	output_height = height;
	output_depth = count / (width * height);
}

Volume& LayerBase::ForwardUnflatten(Volume& input, bool is_training) {
	input_activation = &input;

	if (output_activation.GetLength() != input.GetLength())
		output_activation.Init(output_width, output_height, output_depth, 0.0);

	Volume& output = output_activation;

	int length = input.GetLength();
	for (int i = 0; i < length; i++) {
		output.Set(i, input.Get(i));
	}

	return output_activation;
}

void LayerBase::BackwardUnflatten() {
	Volume& input = *input_activation; // we need to set dw of this
	int length = input.GetLength();

	input.ZeroGradients(); // zero out gradient wrt data

	for (int i = 0; i < length; i++) {
		input.SetGradient(i, output_activation.GetGradient(i));
	}
}

String LayerBase::ToStringUnflatten() const {
	return Format("Unflatten: %dx%dx%d -> %dx%dx%d",
		input_width, input_height, input_depth,
		output_width, output_height, output_depth);
}

}