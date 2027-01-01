#ifndef _ConvNet_RecurrentSession_h_
#define _ConvNet_RecurrentSession_h_

#include "Recurrent.h"
#include "TransformerLayers.h"
#include "GptLayers.h"
#include <functional>

namespace ConvNet {

#ifndef M_LOG2E
#define M_LOG2E 1.44269504088896340736 //log2(e)
#endif

// Forward declaration for GPTModel to avoid circular include issues
class GPTModel;

inline long double log2(const long double x){
    return  log(x) * M_LOG2E;
}

class RecurrentSession : public MatPool {
	
	
protected:
	friend class RecurrentBase;
	
	// Vector
	Array<Array<GraphTree> > graphs;
	
	// ModelVector
	Vector<HighwayModel> hw_model;
	Vector<LSTMModel> lstm_model;
	Vector<RNNModel> rnn_model;   // also used by MODE_TANH_RNN (same shapes, tanh cell)
	Vector<GRUModel> gru_model;
	std::unique_ptr<TransformerCRTP> transformer_model;  // For transformer model
	std::unique_ptr<GPTModel> gpt_model;                // For GPT model
	MatId Whd, bd, Wil;
	MatId noise_i[2];
	
	// Solver
	Vector<Mat> step_cache;
	double decay_rate;
	double smooth_eps;
	
	// Session vars
	Vector<MatId> first_hidden, first_cell;
	Vector<Vector<MatId> > hidden_prevs;
	Vector<Vector<MatId> > cell_prevs;
	Vector<int> hidden_sizes;
	MatId input;
	Mat probs;
	double ppl, cost;
	double regc;
	double learning_rate;
	double clipval;
	double ratio_clipped;
	double initial_bias;
	int mode;
	int input_size;
	int output_size;
	int letter_size;
	int max_graphs;
	
	// New modes are APPENDED so the existing values keep their serialized numbers.
	enum {MODE_RNN, MODE_LSTM, MODE_HIGHWAY, MODE_TRANSFORMER, MODE_GPT,
	      MODE_TANH_RNN,   // 1986/1990 backprop-era cell: plain recurrence with tanh
	      MODE_GRU};       // Cho et al. 2014: update/reset gates, single carrier

	void InitRNN();
	void InitRNN(int i, int j, GraphTree& g);
	void InitLSTM();
	void InitLSTM(int i, int j, GraphTree& g);
	void InitHighway();
	void InitHighway(int i, int j, GraphTree& g);
	void InitGRU();
	void InitGRU(int i, int j, GraphTree& g);
	void InitTransformer();
	void InitGPT();
	void Backward(int seq_end_cursor);
	void SolverStep();
	void ResetPrevs();
	
	
public:
	bool use_tokenization;  // Flag to indicate if we're using tokenization instead of character-level
	typedef RecurrentSession CLASSNAME;
	RecurrentSession();
	~RecurrentSession();
	
	void Init();
	void InitGraphs();
	void Learn(const Vector<int>& index_sequence);
	void Predict(Vector<int>& index_sequence, bool samplei=false, double temperature=1.0, bool continue_sentence=false, int max_predictions=-1);
	void Load(const ValueMap& js);
	void Store(ValueMap& js);
	void Serialize(Stream& s);
	
	double GetPerplexity() const {return ppl;}
	double GetCost() const {return cost;}
	double GetLearningRate() const {return learning_rate;}
	int GetMatCount();
	MatId GetMat(int i);
	int GetGraphCount() {return graphs.GetCount();}
	
	void SetInputSize(int i) {input_size = i;}
	void SetOutputSize(int i) {output_size = i;}
	void SetLearningRate(double d) {learning_rate = d;}
	
	// Getter for mode
	int GetMode() const { return mode; }

	// --- Introspection + streaming-generation support (CharGen2 era demo) ---
	// Purely additive: the existing Learn/Predict paths are not touched.

	int GetLetterSize() const { return letter_size; }
	int GetHiddenLayerCount() const { return hidden_sizes.GetCount(); }
	int GetHiddenLayerSize(int d) const { ASSERT(d >= 0 && d < hidden_sizes.GetCount()); return hidden_sizes[d]; }

	// Trainable parameter total over the active model structures only
	// (pool placeholder/gravity mats from ResetPrevs are deliberately excluded).
	int ParamCount() const;

	// Live activation snapshot: hidden layer d at timestep t, i.e. the state after
	// graphs[t] consumed token t. Valid once that timestep has been forwarded.
	bool CopyHidden(int t, int d, Vector<double>& out) const;

	// Most recent softmax distribution computed inside the engine.
	void CopyProbabilities(Vector<double>& out) const;

	double GetRatioClipped() const { return ratio_clipped; }

	// Optional per-step distribution hook fired inside Learn right after each step's
	// Softmax. Left null in every existing consumer -> zero behavioral change.
	void SetProbsHook(std::function<void(const double*, int)> hook) { probs_hook = hook; }

	// One-step-at-a-time generation mirroring Predict(samplei=true)'s math exactly
	// (same op order, same single RNG draw per step -> bit-identical trajectories
	// under an identical seed). Returns the sampled/argmax id, or <= 0 on END/cap.
	void PrepareGeneration(const Vector<int>* seed = nullptr);
	int  GenerationStep(double temperature, bool samplei, Vector<double>* probs_out = nullptr);
	const Vector<int>& GetGeneratedSequence() const { return gen_sequence; }

private:
	std::function<void(const double*, int)> probs_hook;
	Vector<double> hook_tmp;
	Vector<int> gen_sequence;
	int gen_step = 0;

};

}

#endif
