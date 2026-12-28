#include <Core/Core.h>
#include <ConvNet/ConvNet.h>

using namespace Upp;
using namespace ConvNet;

static int failures = 0;

#define CHECKPASS(cond, what) do { \
    if (cond) { Cout() << "PASS: " << what << "\n"; } \
    else { Cout() << "FAIL: " << what << "\n"; failures++; } \
} while (false)

static void TestXorSgd() {
    // Random init can land in a dead-relu saddle on tiny XOR nets, so allow
    // a few independent attempts before declaring failure.
    static double xd[4][2] = {{0,0},{0,1},{1,0},{1,1}};
    static int    yd[4]    = {0, 1, 1, 0};

    bool converged = false;
    Vector<double> probs;

    for (int attempt = 0; attempt < 3 && !converged; attempt++) {
        Session s;
        s.MakeLayers(
            "[{\"type\":\"input\",\"input_width\":1,\"input_height\":1,\"input_depth\":2},"
            "{\"type\":\"fc\",\"neuron_count\":6,\"activation\":\"relu\"},"
            "{\"type\":\"softmax\",\"class_count\":2}]"
        );
        s.GetTrainer().SetType(TRAINER_SGD);
        s.GetTrainer().SetLearningRate(0.01);
        s.GetTrainer().SetMomentum(0.9);
        s.GetTrainer().SetBatchSize(1);

        Volume v;
        v.Init(2, 1, 1, 0.0);
        for(int epoch = 0; epoch < 600; epoch++) {
            for(int i = 0; i < 4; i++) {
                v.Set(0, xd[i][0]);
                v.Set(1, xd[i][1]);
                s.GetTrainer().Train(v, yd[i], 1.0);
            }
        }

        Vector<double> x01;
        x01.Add(0.0);
        x01.Add(1.0);
        probs = s.Predict(x01);
        converged = probs.GetCount() >= 2 && probs[1] > probs[0];
        if (!converged)
            Cout() << "XOR-SGD attempt " << (attempt + 1) << " did not converge (class0=" << probs[0] << ")\n";
    }

    Cout() << "XOR [0,1]: class0=" << probs[0] << " class1=" << probs[1] << "\n";
    CHECKPASS(converged, "XOR training converges (SGD)");
}

static void TestReshapeLayers() {
    // input(2x2x1) -> flatten -> fc(8) -> unflatten(2x2) => output should be 2x2x2
    Session s;
    bool ok = s.MakeLayers(
        "[{\"type\":\"input\",\"input_width\":2,\"input_height\":2,\"input_depth\":1},"
        "{\"type\":\"flatten\"},"
        "{\"type\":\"fc\",\"neuron_count\":8},"
        "{\"type\":\"unflatten\",\"width\":2,\"height\":2}]"
    );
    CHECKPASS(ok, "MakeLayers accepts flatten/unflatten/rmsprop-style JSON");
    if (!ok || s.GetLayerCount() != 4) { CHECKPASS(false, "reshape layer count"); return; }

    CHECKPASS(String(s.GetLayer(1).GetKey()) == "flatten", "layer key 'flatten'");
    CHECKPASS(String(s.GetLayer(3).GetKey()) == "unflatten", "layer key 'unflatten'");

    LayerBase& flat = s.GetLayer(1);
    LayerBase& fullyconn = s.GetLayer(2);
    LayerBase& unflat = s.GetLayer(3);

    Volume v;
    v.Init(2, 2, 1, 0.0);
    for (int i = 0; i < 4; i++) v.Set(i, i + 1.0);

    Volume& f_out = flat.Forward(v, true);
    CHECKPASS(flat.output_width == 1 && flat.output_height == 1 && f_out.GetLength() == 4,
          "flatten presents 2x2x1 as a flat vector of 4");

    bool flat_copy_ok = true;
    for (int i = 0; i < 4; i++)
        if (f_out.Get(i) != v.Get(i)) flat_copy_ok = false;
    CHECKPASS(flat_copy_ok, "flatten preserves element order");

    Volume& c_out = fullyconn.Forward(f_out, true);
    CHECKPASS(c_out.GetLength() == 8, "fc(8) emits 8 elements");

    Volume& u_out = unflat.Forward(c_out, true);
    CHECKPASS(unflat.output_width == 2 && unflat.output_height == 2 && unflat.output_depth == 2,
          "unflatten(2x2) reshapes 8 elements to 2x2x2");

    bool unflat_copy_ok = true;
    for (int i = 0; i < 8; i++)
        if (u_out.Get(i) != c_out.Get(i)) unflat_copy_ok = false;
    CHECKPASS(unflat_copy_ok, "unflatten preserves element order");

    // gradient round trip: set grads on the unflatten output, they must land
    // unchanged on its input buffer
    for (int i = 0; i < 8; i++) u_out.SetGradient(i, 0.5 + i);
    unflat.Backward();
    bool grad_ok = true;
    for (int i = 0; i < 8; i++)
        if (c_out.GetGradient(i) != 0.5 + i) grad_ok = false;
    CHECKPASS(grad_ok, "unflatten backward routes gradients back by index");

    for (int i = 0; i < 4; i++) f_out.SetGradient(i, 1.0 + i);
    flat.Backward();
    bool fgrad_ok = true;
    for (int i = 0; i < 4; i++)
        if (v.GetGradient(i) != 1.0 + i) fgrad_ok = false;
    CHECKPASS(fgrad_ok, "flatten backward routes gradients back by index");

    // element-count mismatch must be rejected
    Session bad;
    bool threw = false;
    bool bad_ok = true;
    try {
        bad_ok = bad.MakeLayers(
            "[{\"type\":\"input\",\"input_width\":2,\"input_height\":2,\"input_depth\":1},"
            "{\"type\":\"flatten\"},"
            "{\"type\":\"fc\",\"neuron_count\":6},"
            "{\"type\":\"unflatten\",\"width\":2,\"height\":2}]");
    } catch (...) {
        threw = true;
    }
    CHECKPASS(!bad_ok || threw, "unflatten rejects element counts that do not divide evenly");

    // ToString must not panic for either type
    bool ts_ok = true;
    try {
        String t1 = flat.ToString();
        String t2 = unflat.ToString();
        ts_ok = !t1.IsEmpty() && !t2.IsEmpty();
    } catch (...) {
        ts_ok = false;
    }
    CHECKPASS(ts_ok, "flatten/unflatten ToString works");
}

static void TestRmspropXor() {
    Session s;
    bool ok = s.MakeLayers(
        "[{\"type\":\"input\",\"input_width\":1,\"input_height\":1,\"input_depth\":2},"
        "{\"type\":\"fc\",\"neuron_count\":6,\"activation\":\"relu\"},"
        "{\"type\":\"softmax\",\"class_count\":2},"
        "{\"type\":\"rmsprop\",\"learning_rate\":0.02,\"ro\":0.9}]"
    );
    CHECKPASS(ok, "MakeLayers accepts an rmsprop trainer row");
    if (!ok) return;

    CHECKPASS(String(s.GetTrainer().GetKey()) == "rmsprop", "trainer resolves to 'rmsprop'");

    double cost0 = 0;
    Volume v;
    v.Init(2, 1, 1, 0.0);
    static double xd[4][2] = {{0,0},{0,1},{1,0},{1,1}};
    static int    yd[4]    = {0, 1, 1, 0};

    s.GetTrainer().Train(v, yd[0], 1.0);
    cost0 = s.GetTrainer().GetCostLoss();

    for(int epoch = 0; epoch < 600; epoch++) {
        for(int i = 0; i < 4; i++) {
            v.Set(0, xd[i][0]);
            v.Set(1, xd[i][1]);
            s.GetTrainer().Train(v, yd[i], 1.0);
        }
    }

    CHECKPASS(s.GetTrainer().GetCostLoss() < cost0, "rmsprop reduces the training cost");

    Vector<double> x01;
    x01.Add(0.0);
    x01.Add(1.0);
    Vector<double> probs = s.Predict(x01);
    Cout() << "XOR [0,1] via rmsprop: class0=" << probs[0] << " class1=" << probs[1] << "\n";
    CHECKPASS(probs.GetCount() >= 2 && probs[1] > probs[0], "XOR training converges (rmsprop)");
}

static void TestDiffusionTopology() {
    // Exact layer recipe used by examples/DiffusionModel: conv/pool/deconv
    // encoder-decoder ending in a 1x1 deconv head (deconv tails accept
    // vector targets in Net::Backward, bare conv tails do not).
    Session s;
    bool ok = s.MakeLayers(
        "[{\"type\":\"input\",\"input_width\":28,\"input_height\":28,\"input_depth\":2},"
        "{\"type\":\"conv\",\"width\":3,\"height\":3,\"filter_count\":32,\"stride\":1,\"pad\":1,\"activation\":\"relu\"},"
        "{\"type\":\"pool\",\"width\":2,\"height\":2},"
        "{\"type\":\"conv\",\"width\":3,\"height\":3,\"filter_count\":64,\"stride\":1,\"pad\":1,\"activation\":\"relu\"},"
        "{\"type\":\"conv\",\"width\":3,\"height\":3,\"filter_count\":64,\"stride\":1,\"pad\":1,\"activation\":\"relu\"},"
        "{\"type\":\"deconv\",\"width\":4,\"height\":4,\"filter_count\":32,\"stride\":2,\"pad\":1,\"activation\":\"relu\"},"
        "{\"type\":\"conv\",\"width\":3,\"height\":3,\"filter_count\":32,\"stride\":1,\"pad\":1,\"activation\":\"relu\"},"
        "{\"type\":\"deconv\",\"width\":1,\"height\":1,\"filter_count\":1,\"stride\":1,\"pad\":0},"
        "{\"type\":\"adam\",\"learning_rate\":0.0002,\"beta1\":0.5,\"batch_size\":16,\"l2_decay\":0.0001}]"
    );
    CHECKPASS(ok, "MakeLayers accepts the DiffusionModel conv/pool/deconv topology");
    if (!ok) return;

    // MakeLayers appends a separate activation layer after every row that
    // carries an "activation" key, so geometry is checked at stable
    // checkpoints instead of fixed indices: pool halves 28->14, the
    // stride-2 deconv restores 14->28, and the head yields 28x28x1.
    CHECKPASS(s.GetLayerCount() == 13, "topology builds 13 layers (incl. inserted activations)");

    bool dims_ok = s.GetLayerCount() == 13;
    auto check_dim = [&](int i, int w, int h, int d) {
        if (!dims_ok) return;
        LayerBase& l = s.GetLayer(i);
        if (l.output_width != w || l.output_height != h || l.output_depth != d) {
            Cout() << "  layer " << i << " (" << l.GetKey() << "): got " << l.output_width << "x" << l.output_height << "x" << l.output_depth
                   << ", expected " << w << "x" << h << "x" << d << "\n";
            dims_ok = false;
        }
    };
    check_dim(3, 14, 14, 32);   // pool
    check_dim(8, 28, 28, 32);   // deconv(stride 2) upsample
    check_dim(12, 28, 28, 1);   // 1x1 deconv head
    CHECKPASS(dims_ok, "pool halves 28->14 and deconv(stride 2) restores 14->28");

    Volume v;
    v.Init(28, 28, 2, 0.0);
    for (int i = 0; i < 28 * 28 * 2; i++) v.Set(i, Randomf());

    Net& net = s.GetNetwork();
    Volume& out = net.Forward(v, true);
    CHECKPASS(out.GetWidth() == 28 && out.GetHeight() == 28 && out.GetDepth() == 1,
          "DiffusionModel forward pass yields a 28x28x1 noise prediction");

    Vector<double> target(28 * 28);
    for (int i = 0; i < 28 * 28; i++) target[i] = Randomf() * 2.0 - 1.0;

    bool bw_ok = true;
    double loss = 0;
    try {
        loss = net.Backward(target);
    } catch (...) {
        bw_ok = false;
    }
    CHECKPASS(bw_ok && loss == loss && fabs(loss) < 1e100, "deconv-tail vector Backward produces a finite loss");
}

CONSOLE_APP_MAIN {
    TestXorSgd();
    TestReshapeLayers();
    TestRmspropXor();
    TestDiffusionTopology();

    if (failures == 0) {
        Cout() << "ALL TESTS PASSED\n";
        SetExitCode(0);
    }
    else {
        Cout() << failures << " TEST(S) FAILED\n";
        SetExitCode(1);
    }
}