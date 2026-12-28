#include "DiffusionModel.h"

DiffusionModelLayer::DiffusionModelLayer() {
}

void DiffusionModelLayer::BuildSchedule() {
	// Linear beta schedule as used in the original DDPM paper
	betas.SetCount(timesteps);
	alphas.SetCount(timesteps);
	alpha_bars.SetCount(timesteps);

	double beta_start = 0.0001;
	double beta_end = 0.02;
	for (int i = 0; i < timesteps; i++) {
		betas[i] = beta_start + (double)i / (timesteps - 1) * (beta_end - beta_start);
		alphas[i] = 1.0 - betas[i];
		if (i == 0) {
			alpha_bars[i] = alphas[i];
		} else {
			alpha_bars[i] = alpha_bars[i-1] * alphas[i];
		}
	}
}

String DiffusionModelLayer::NetworkJson() const {
	// Compact encoder/decoder noise predictor built only from layer types the
	// engine registers: conv / pool / deconv. Geometry: 28 -> pool -> 14 ->
	// deconv(stride 2) -> 28, with a final 1x1 deconv head producing the
	// predicted noise volume (a deconv tail accepts vector targets in
	// Net::Backward, unlike a bare conv tail).
	return String()
		+ "[\n"
		+ "\t{\"type\":\"input\", \"input_width\":" + FormatInt(input_width) + ", \"input_height\":" + FormatInt(input_height) + ", \"input_depth\":" + FormatInt(input_depth + 1) + "},\n"  // +1 for the timestep channel
		+ "\t{\"type\":\"conv\", \"width\":3, \"height\":3, \"filter_count\":32, \"stride\":1, \"pad\":1, \"activation\":\"relu\"},\n"
		+ "\t{\"type\":\"pool\", \"width\":2, \"height\":2},\n"
		+ "\t{\"type\":\"conv\", \"width\":3, \"height\":3, \"filter_count\":64, \"stride\":1, \"pad\":1, \"activation\":\"relu\"},\n"
		+ "\t{\"type\":\"conv\", \"width\":3, \"height\":3, \"filter_count\":64, \"stride\":1, \"pad\":1, \"activation\":\"relu\"},\n"
		+ "\t{\"type\":\"deconv\", \"width\":4, \"height\":4, \"filter_count\":32, \"stride\":2, \"pad\":1, \"activation\":\"relu\"},\n"
		+ "\t{\"type\":\"conv\", \"width\":3, \"height\":3, \"filter_count\":32, \"stride\":1, \"pad\":1, \"activation\":\"relu\"},\n"
		+ "\t{\"type\":\"deconv\", \"width\":1, \"height\":1, \"filter_count\":" + FormatInt(input_depth) + ", \"stride\":1, \"pad\":0},\n"  // linear noise-prediction head
		+ "\t{\"type\":\"adam\", \"learning_rate\":0.0002, \"beta1\":0.5, \"batch_size\":16, \"l2_decay\":0.0001}\n"
		+ "]\n";
}

void DiffusionModelLayer::Init() {
	BuildSchedule();

	if (!model.MakeLayers(NetworkJson()))
		throw Exc("Diffusion model network loading failed");
}

void DiffusionModelLayer::Train() {
	Net& net = model.GetNetwork();

	// Sample a real image from the dataset
	SessionData& data = model.Data();
	int real_idx = Random(data.GetDataCount());
	const Vector<double>& real_image_vec = data.Get(real_idx);
	Volume real_image;
	real_image.Set(input_width, input_height, input_depth, real_image_vec);

	// Sample a random timestep and the matching noise level
	int t = Random(timesteps);
	double sqrt_alpha_bar_t = sqrt(alpha_bars[t]);
	double sqrt_one_minus_alpha_bar_t = sqrt(1.0 - alpha_bars[t]);

	// Forward diffusion process: x_t = sqrt(abar_t) * x_0 + sqrt(1-abar_t) * eps
	Volume noise;
	noise.Init(input_width, input_height, input_depth, 0.0);
	for (int i = 0; i < input_width * input_height * input_depth; i++)
		noise.Set(i, 2.0 * Randomf() - 1.0);

	Volume noised_image;
	noised_image.Init(input_width, input_height, input_depth, 0.0);
	for (int w = 0; w < input_width; w++) {
		for (int h = 0; h < input_height; h++) {
			for (int d = 0; d < input_depth; d++) {
				double px = sqrt_alpha_bar_t * real_image.Get(w, h, d) + sqrt_one_minus_alpha_bar_t * noise.Get(w, h, d);
				noised_image.Set(w, h, d, max(-1.0, min(1.0, px)));
			}
		}
	}

	// Append the normalized timestep as an extra channel
	Volume input_with_timestep;
	input_with_timestep.Init(input_width, input_height, input_depth + 1, 0.0);
	for (int w = 0; w < input_width; w++) {
		for (int h = 0; h < input_height; h++) {
			for (int d = 0; d < input_depth; d++)
				input_with_timestep.Set(w, h, d, noised_image.Get(w, h, d));
			input_with_timestep.Set(w, h, input_depth, (double)t / timesteps);
		}
	}

	// Predict the noise and regress towards it (MSE handled by the deconv tail)
	Volume& predicted_noise = net.Forward(input_with_timestep, true);

	int count = input_width * input_height * input_depth;
	Vector<double> target(count);
	for (int i = 0; i < count; i++)
		target[i] = noise.Get(i);

	double loss = net.Backward(target);
	loss_av.Add(loss);

	model.GetTrainer().TrainImplem();
}

Volume DiffusionModelLayer::DenoiseStep(Volume& x, int t) {
	Net& net = model.GetNetwork();

	Volume input_with_timestep;
	input_with_timestep.Init(input_width, input_height, input_depth + 1, 0.0);
	for (int w = 0; w < input_width; w++) {
		for (int h = 0; h < input_height; h++) {
			for (int d = 0; d < input_depth; d++)
				input_with_timestep.Set(w, h, d, x.Get(w, h, d));
			input_with_timestep.Set(w, h, input_depth, (double)t / timesteps);
		}
	}

	Volume& predicted_noise = net.Forward(input_with_timestep, false);

	double alpha_t = alphas[t];
	double alpha_bar_t = alpha_bars[t];

	// Reverse-process posterior mean coefficients
	double coeff1 = 1.0 / sqrt(alpha_t);
	double coeff2 = (1.0 - alpha_t) / sqrt(1.0 - alpha_bar_t);

	Volume result;
	result.Init(input_width, input_height, input_depth, 0.0);
	for (int w = 0; w < input_width; w++) {
		for (int h = 0; h < input_height; h++) {
			for (int d = 0; d < input_depth; d++) {
				double mean = coeff1 * (x.Get(w, h, d) - coeff2 * predicted_noise.Get(w, h, d));

				// Toy variance injection: skip only on the final step
				double variance = 0.0;
				if (t > 0)
					variance = sqrt(betas[t]) * (Randomf() * 2.0 - 1.0);

				result.Set(w, h, d, max(-1.0, min(1.0, mean + variance)));
			}
		}
	}

	x = result;
	return x;
}

Volume DiffusionModelLayer::Generate() {
	// Start from pure noise and run the reverse process from t=T-1 down to 0
	Volume x;
	x.Init(input_width, input_height, input_depth, 0.0);
	for (int i = 0; i < input_width * input_height * input_depth; i++)
		x.Set(i, 2.0 * Randomf() - 1.0);

	for (int t = timesteps - 1; t >= 0; t--)
		DenoiseStep(x, t);

	return x;
}

double DiffusionModelLayer::PickAverageCost() {
	double d = loss_av.mean;
	loss_av.Clear();
	return d;
}