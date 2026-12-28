#include "Training.h"


namespace ConvNet {

// RMSProp (Tieleman & Hinton, 2012): scale each parameter's learning rate by
// the inverse root of an exponential moving average of squared gradients.
// The xsum accumulator (shared with Adam's second moment) is reused here.

void TrainerBase::TrainImplemRmsprop() {

	iter_count++;

	if ((iter_count % batch_size) == 0) {
		Vector<ParametersAndGradients>& parametersAndGradients = net->GetParametersAndGradients();

		// initialize the squared-gradient accumulators once on the first update
		if (xsum.GetCount() == 0) {
			for (int i = 0; i < parametersAndGradients.GetCount(); i++) {
				ParametersAndGradients& t = parametersAndGradients[i];
				xsum.Add().SetCount(t.volume->GetLength(), 0.0);
			}
		}

		for (int i = 0; i < parametersAndGradients.GetCount(); i++) {
			ParametersAndGradients& parametersAndGradient = parametersAndGradients[i];

			Volume& vol = *parametersAndGradient.volume;

			double l2_decay_mul = IF_NULL_1(parametersAndGradient.l2_decay_mul);
			double l1_decay_mul = IF_NULL_1(parametersAndGradient.l1_decay_mul);
			double l2_decay = this->l2_decay * l2_decay_mul;
			double l1_decay = this->l1_decay * l1_decay_mul;

			int plen = vol.GetLength();
			for (int j = 0; j < plen; j++) {
				l2_decay_loss += l2_decay * vol.Get(j) * vol.Get(j) / 2; // accumulate weight decay loss
				l1_decay_loss += l1_decay * fabs(vol.Get(j));
				double l1_grad = l1_decay * (vol.Get(j) > 0 ? 1 : -1);
				double l2_grad = l2_decay * vol.Get(j);

				double gij = (l2_grad + l1_grad + vol.GetGradient(j)) / batch_size; // raw batch gradient

				Vector<double>& xsumi = xsum[i];
				xsumi[j] = ro * xsumi[j] + (1.0 - ro) * gij * gij; // EMA of squared gradients

				double dx = -1.0 * learning_rate * gij / (sqrt(xsumi[j]) + eps);
				vol.Set(j, vol.Get(j) + dx);

				vol.SetGradient(j, 0.0); // zero out gradient so that we can begin accumulating anew
			}
		}
	}
}

String TrainerBase::ToStringRmsprop() const {
	return Format("RMSProp: batch_size:%d, cost_loss:%2!,n, cost_reward:%2!,n,"
		"learning_rate:%2!,n, eps:%2!,n, ro:%2!,n, l1_decay:%2!,n, l2_decay:%2!,n,"
		"l1_decay_loss:%2!,n, l2_decay_loss:%2!,n",
		batch_size, cost_loss, cost_reward, learning_rate, eps, ro,
		l1_decay, l2_decay, l1_decay_loss, l2_decay_loss);
}

}