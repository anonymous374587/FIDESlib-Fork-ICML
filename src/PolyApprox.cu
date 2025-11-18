//
// LICENSE: FIDESLIB AUTHORS
// THIS FILE IS MODIFIED BY ANONYMOUS374587 FOR SP ARTIFACT SUBMISSION
//
#include "PolyApprox.cuh"

// Softmax
std::vector<double> cheb_coeff_exp_softmax_1 = {2.53213, 1.13032, 0.271495, 0.0443368, 0.00547424, 0.000542926, 4.49773e-05, 3.19844e-06, 1.99212e-07, 1.10368e-08, 5.5059e-10, 2.49795e-11, 1.03914e-12, 3.99088e-14, 1.76514e-15, 1.96862e-16, -1.32079e-17, 1.40569e-16, 1.23913e-16, -1.43947e-16, 3.08643e-17, -2.166e-16, -3.91206e-17, -3.18494e-16, -6.44747e-16, -8.80072e-17, 1.77988e-16, 7.41657e-16};
std::vector<double> cheb_coeff_inv_softmax1_27 = {5.44283, 0.596525, -0.241373, 0.141981, -0.0968308, 0.0715189, -0.0555137, 0.0445659, -0.0366489, 0.03068, -0.0260309, 0.0223132, -0.0192746, 0.0167442, -0.0146025, 0.0127633, -0.011163, 0.00975347, -0.0084977, 0.00736661, -0.00633693, 0.00538976, -0.00450947, 0.00368287, -0.00289863, 0.00214682, -0.0014185, 0.000705484};
std::vector<double> cheb_coeff_inv_softmax2_27 = {0.302733, -0.277884, 0.218387, -0.150772, 0.0936511, -0.0533594, 0.0283131, -0.0141566, 0.00673172, -0.00306667, 0.00134625, -0.000572233, 0.000236433, -9.52668e-05, 3.75372e-05, -1.44967e-05, 5.49824e-06, -2.05145e-06, 7.54085e-07, -2.73437e-07, 9.79177e-08, -3.46627e-08, 1.21406e-08, -4.21048e-09, 1.44675e-09, -4.92363e-10, 1.64628e-10, -4.97485e-11};
std::vector<double> cheb_coeff_squareroot = {1.27602, 0.422057, -0.0831181, 0.034888, -0.0189042, 0.0116934, -0.00784638, 0.00556284, -0.00410315, 0.00311777, -0.00242412, 0.00191931, -0.00154183, 0.00125309, -0.00102792, 0.000849306, -0.000705466, 0.000588, -0.000490798, 0.000409323, -0.000340142, 0.00028061, -0.00022865, 0.0001826, -0.000141104, 0.000103023, -6.73804e-05, 3.33062e-05};

// LayerNorm
std::vector<double> cheb_coeff_inv_layernorm = {0.746083, -0.491487, 0.406744, -0.356017, 0.319894, -0.2919, 0.26909, -0.249875, 0.233303, -0.218755, 0.205809, -0.19416, 0.183585, -0.173914, 0.165011, -0.156773, 0.149113, -0.141961, 0.135258, -0.128956, 0.123013, -0.117393, 0.112066, -0.107004, 0.102184, -0.0975847, 0.0931888, -0.0889794, 0.0849418, -0.0810629, 0.0773307, -0.0737343, 0.0702639, -0.0669104, 0.0636656, -0.0605218, 0.057472, -0.0545095, 0.0516284, -0.0488229, 0.0460877, -0.0434178, 0.0408085, -0.0382555, 0.0357544, -0.0333013, 0.0308925, -0.0285242, 0.0261931, -0.0238957, 0.021629, -0.0193897, 0.0171749, -0.0149817, 0.0128071, -0.0106485, 0.0085031, -0.00636818, 0.00424111, -0.00211925};
std::vector<double> cheb_coeff_squareroot_ln = {12.7311, 4.24497, -0.849063, 0.36373, -0.201844, 0.128188, -0.0884738, 0.0646028, -0.0491206, 0.0384952, -0.0308759, 0.0252164, -0.0208882, 0.0174956, -0.0147789, 0.0125618, -0.0107213, 0.00916916, -0.00784073, 0.00668756, -0.00567265, 0.00476723, -0.00394845, 0.0031978, -0.0025, 0.00184207, -0.00121272, 0.000601835};

// tanh: [-20, 20]
std::vector<double> cheb_coeff_tanh = {0, 1.27193, 7.7329e-18, -0.4205, -4.52927e-17, 0.248201, 3.3141e-18, -0.173019, 3.20363e-17, 0.130316, 5.08162e-17, -0.102484, 7.18055e-17, 0.0827599, 4.86068e-17, -0.067992, -4.30833e-17, 0.0565105, 3.74493e-16, -0.0473451, 3.3141e-17, 0.0398897, -2.22045e-16, -0.0337426, 1.59077e-16, 0.0286246, 3.19258e-16, -0.024333, 5.13685e-16, 0.0207157, -1.65705e-17, -0.0176553, -2.65128e-17, 0.0150589, -2.04369e-16, -0.0128517, 1.1047e-18, 0.0109727, 1.07377e-15, -0.00937123, 3.63446e-16, 0.00800534, 1.98846e-17, -0.00683965, -1.44716e-16, 0.00584441, -1.96637e-16, -0.00499444, 3.75598e-16, 0.00426835, 3.64551e-17, -0.003648, -1.82275e-16, 0.00311791, 3.49085e-16, -0.00266492, -9.61089e-17, 0.00227779, 1.22732e-15, -0.00194692, -6.18632e-17, 0.00166413, 6.84914e-17, -0.00142242, 3.57923e-16, 0.00121583, -2.19835e-16, -0.00103925, -9.42309e-16, 0.000888317, -1.25936e-16, -0.000759305, 3.40247e-16, 0.000649032, 3.41352e-16, -0.000554773, 3.53504e-17, 0.000474204, 5.5014e-16, -0.000405337, 3.73388e-16, 0.000346471, 3.14839e-16, -0.000296154, 5.78863e-16, 0.000253144, 8.56142e-16, -0.000216381, 7.51196e-17, 0.000184957, 9.86497e-16, -0.000158096, -4.08739e-17, 0.000135136, 1.73659e-15, -0.000115511, -6.40726e-17, 9.87357e-05, -2.72861e-16, -8.43967e-05, 1.03179e-15, 7.214e-05, -4.50717e-16, -6.16634e-05, 1.02185e-15, 5.27082e-05, 5.02638e-16, -4.50536e-05, -8.6498e-16, 3.85106e-05, 9.0254e-16, -3.29179e-05, -3.94378e-16, 2.81373e-05, -7.11426e-16, -2.4051e-05, 3.75598e-16, 2.05582e-05, 7.90965e-16, -1.75726e-05, -2.48557e-16, 1.50206e-05, 5.70025e-16, -1.28392e-05, 2.55075e-15, 1.09746e-05, -3.62341e-16, -9.38074e-06, -7.62243e-17, 8.01838e-06, -2.9385e-16, -6.85387e-06, -2.69547e-16, 5.85847e-06, 1.6681e-16, -5.00762e-06, 1.82662e-15, 4.28033e-06, -9.61089e-17, -3.65866e-06, 4.44089e-16, 3.12726e-06, 1.83932e-16, -2.67302e-06, 1.12017e-15, 2.28473e-06, 2.3972e-16, -1.95282e-06, 1.08813e-16, 1.66909e-06, -4.97115e-16, -1.42654e-06, 1.03952e-15, 1.21919e-06, -1.3864e-16, -1.04193e-06, 8.89283e-17, 8.90373e-07, 3.5737e-16, -7.60785e-07, 6.95961e-17, 6.4997e-07, -7.01484e-17, -5.55191e-07, 7.02589e-16, 4.74112e-07, 1.14668e-15, -4.0473e-07, 1.23284e-15, 3.45335e-07, 4.00454e-17, -2.94461e-07, -8.68294e-16, 2.50852e-07, 5.91014e-17, -2.13433e-07, -7.83508e-16, 1.8128e-07, 2.66233e-16, -1.536e-07, -1.06963e-15, 1.2971e-07, -8.50619e-17, -1.0902e-07, -1.47588e-15, 9.10205e-08, -1.99799e-15, -7.52666e-08, -3.30512e-15, 6.13699e-08, -1.87619e-15, -4.89874e-08, -2.1271e-15, 3.78136e-08, 1.33047e-15, -2.75729e-08, 5.28668e-15, 1.80125e-08, -1.88969e-15, -8.89647e-09, -1.85089e-16};

// gelu: [-20, 20] 
std::vector<double> cheb_coeff_relu = {1, 0.635822, 5.56603e-17, -0.209827, -1.12097e-17, 0.123397, -4.48661e-17, -0.0855298, 2.50288e-17, 0.063909, 1.88287e-18, -0.0497338, 2.41997e-17, 0.0396273, 4.63997e-17, -0.032018, -2.72255e-17, 0.0260762, -4.21304e-17, -0.021321, 7.41397e-17, 0.0174533, 1.50102e-16, -0.014275, 4.45131e-17, 0.0116478, 8.66756e-17, -0.00947079, -3.74048e-17, 0.00766665, 3.93415e-16, -0.0061744, 2.49301e-16, 0.00494432, 1.5742e-16, -0.00393504, 4.98387e-17, 0.00311153, -7.53384e-17, -0.00244393, -7.15577e-16, 0.00190663, -9.94345e-17, -0.0014777, 4.47672e-17, 0.00113843, 5.02118e-18, -0.000872989, 1.96112e-17, 0.000668154, 1.28816e-16, -0.00051305, -1.7461e-17, 0.000398947, 8.11961e-17, -0.000319084, -8.42152e-17, 0.000268526, 1.72664e-16, -0.000244044};

namespace FIDESlib::CKKS { 

void evalFunction(FIDESlib::CKKS::Ciphertext& ctxt,
                  std::vector<double> cheb_coeff, int numSlots, double lower_bound = -1, double upper_bound = 1, bool bts = false) {
    // affine transformation to scale
    if (!(lower_bound == -1.0 && upper_bound == 1.0)) {
        double scale = 2.0 / (upper_bound - lower_bound);
        double shift = -(upper_bound + lower_bound) / (upper_bound - lower_bound);

            if (scale != 1){
                ctxt.multScalar(scale);
            }
            ctxt.addScalar(shift);
            lower_bound = -1;
            upper_bound = 1;
        }

        if (bts == true) {
            Bootstrap(ctxt, numSlots);
        }
        evalChebyshevSeries(ctxt, cheb_coeff, lower_bound, upper_bound);
    }

    void evalTanh(FIDESlib::CKKS::Ciphertext& ctxt, int numSlots, double lower_bound, double upper_bound, bool bts){
        
        evalFunction(ctxt, cheb_coeff_tanh, numSlots, -20, 20, bts);
        
    }

    void EvalTanh_Matrix(std::vector<std::vector<FIDESlib::CKKS::Ciphertext>>& ctxt, 
                int numSlots, double lower_bound, double upper_bound, bool bts){
        
        for (size_t i = 0; i < ctxt.size(); i++) {
            for (size_t j = 0; j < ctxt[0].size(); j++) {
                evalTanh(ctxt[i][j], numSlots, lower_bound, upper_bound, bts);
            }
        }
    }

    void evalRelu(FIDESlib::CKKS::Ciphertext& ctxt, int numSlots){

        Context& cc_ = ctxt.cc_;
        ContextData& cc = ctxt.cc;
        
        Ciphertext tmp(ctxt.cc_);
        tmp.copy(ctxt);

        evalFunction(ctxt, cheb_coeff_relu, numSlots, -20, 20, true);   // Approximation to GeLU / x

        Bootstrap(ctxt, numSlots);
    
        ctxt.mult(ctxt, tmp);     // GeLU

    }

    void EvalSoftmax(FIDESlib::CKKS::Ciphertext& ctxt, lbcrypto::Ciphertext<lbcrypto::DCRTPoly>& ctxt_cpu, 
                    lbcrypto::PrivateKey<lbcrypto::DCRTPoly> privateKey,
                    FIDESlib::CKKS::Plaintext& mask_token, std::vector<FIDESlib::CKKS::Plaintext>& mask_broadcast, FIDESlib::CKKS::Plaintext& mask_mean, FIDESlib::CKKS::Plaintext& mask_max,         
                    int numSlots, int blockSize, int bStepAcc, int token_length, bool bts, int test_case, int layerNo, int long_input, double num_sigma){
        bool print = false;  // for debugging 

        Context& cc_ = ctxt.cc_;
        ContextData& cc = ctxt.cc;

        auto context = ctxt_cpu->GetCryptoContext();    // for debugging 

        int accum_size = 1 << static_cast<int>(std::ceil(std::log2(token_length)));
        // int accum_size = blockSize;

        if (test_case > 0) {      
            ctxt.multPt(mask_token);

            Ciphertext mean(ctxt.cc_);
            mean.copy(ctxt);
            Accumulate(mean, bStepAcc, 1, accum_size);

            Plaintext mask_mean_(cc_);
            mask_mean_.copy(mask_broadcast[1 + long_input * 2]);
            mask_mean_.multScalar(1.0 / token_length, true);
            mean.multPt(mask_mean_);
            Broadcast(mean, bStepAcc, 1, accum_size);

            Ciphertext var(cc_);
            var.copy(ctxt);
            var.sub(mean);  // ctxt - mean = var

            var.mult(var, var);

            Ciphertext sum_var(ctxt.cc_);
            sum_var.copy(var);
            Accumulate(sum_var, bStepAcc, 1, accum_size);
            sum_var.multPt(mask_mean_);
            Broadcast(sum_var, bStepAcc, 1, accum_size);

            // Square root
            evalFunction(sum_var, cheb_coeff_squareroot, numSlots, 0.001, 1, bts); // prescaled

            Ciphertext musigma(ctxt.cc_);
            musigma.copy(mean);

            sum_var.multScalar(num_sigma);  // k·σ
            musigma.add(sum_var);           // mu + k·σ

            ctxt.sub(musigma);
        }

        // Exponential
        evalFunction(ctxt, cheb_coeff_exp_softmax_1, numSlots, -1, 1, bts); // prescaled

        if (bts){ Bootstrap(ctxt, numSlots); }
        for (int i=0; i < 4; i++){
            ctxt.mult(ctxt, ctxt);    
        

        ctxt.multPt(mask_token);

        Ciphertext scores_sum(ctxt.cc_);
        scores_sum.copy(ctxt);
        FIDESlib::CKKS::Accumulate(scores_sum, bStepAcc, 1, accum_size);

        scores_sum.multPt(mask_broadcast[0 + long_input * 2]); 

        Broadcast(scores_sum, bStepAcc, 1, accum_size);

        if (bts){ Bootstrap(scores_sum, numSlots); }  

        Ciphertext scores_sum_x(scores_sum.cc_);
        scores_sum_x.copy(scores_sum);

        scores_sum.addScalar(-(1e4 + 1)/(1e4 - 1));
        double scale = 2.0 / (1e4 - 1);
        scores_sum_x.multScalar(1 / scale);

        // // 1/x step 1
        evalFunction(scores_sum, cheb_coeff_inv_softmax1_27, numSlots, -1, 1);

        ////////////////////////////////////
        if (print) {
            std::cout << "Step 8 " << std::endl;
            std::cout << "#: " << scores_sum.getLevel() << " " << scores_sum.NoiseLevel << std::endl;            
            FIDESlib::CKKS::RawCipherText raw_res;
            scores_sum.store(raw_res);
            auto result2(ctxt_cpu->Clone());
            GetOpenFHECipherText(result2, raw_res);

            lbcrypto::Plaintext result_pt;
            context->Decrypt(privateKey, result2, &result_pt);
            result_pt->SetLength(4);
            std::cout << result_pt << std::endl;
        }
        ////////////////////////////////////
        if (bts){ Bootstrap(scores_sum, numSlots); }

        // // 1/x step 2
        evalFunction(scores_sum, cheb_coeff_inv_softmax2_27, numSlots, 1, 3, bts);

        if (bts){ Bootstrap(scores_sum, numSlots); }

        // NewtonRaphson
        NewtonRaphsonInv(scores_sum_x, scores_sum, 3, ctxt, ctxt_cpu, privateKey);
        if (bts){ Bootstrap(scores_sum, numSlots); }

        ctxt.mult(ctxt, scores_sum);
    }
    

    void EvalSoftmax_Matrix(std::vector<std::vector<FIDESlib::CKKS::Ciphertext>>& ctxt, lbcrypto::Ciphertext<lbcrypto::DCRTPoly>& ctxt_cpu, lbcrypto::PrivateKey<lbcrypto::DCRTPoly> privateKey, 
                FIDESlib::CKKS::Plaintext& mask_token, std::vector<FIDESlib::CKKS::Plaintext>& mask_broadcast, FIDESlib::CKKS::Plaintext& mask_mean, FIDESlib::CKKS::Plaintext& mask_max, int numSlots, 
                int blockSize, int bStepAcc, int token_length, bool bts, int test_case, int layerNo, int long_input, double num_sigma){
        
        for (size_t i = 0; i < ctxt.size(); i++) {
            for (size_t j = 0; j < ctxt[0].size(); j++) {
                EvalSoftmax(ctxt[i][j], ctxt_cpu, privateKey, mask_token, mask_broadcast, mask_mean, mask_max, numSlots, blockSize, bStepAcc, token_length, bts, test_case, layerNo, long_input, num_sigma);
            }
        }
    }

    void EvalGelu_Matrix(std::vector<std::vector<FIDESlib::CKKS::Ciphertext>>& ctxt, int numSlots, int test_case){
        
        for (size_t i = 0; i < ctxt.size(); i++) {
            for (size_t j = 0; j < ctxt[0].size(); j++) {
                evalRelu(ctxt[i][j], numSlots);    // GeLU
            }
        }
    }

    void EvalLayerNorm(FIDESlib::CKKS::Ciphertext& ctxt, lbcrypto::Ciphertext<lbcrypto::DCRTPoly>& ctxt_cpu, lbcrypto::PrivateKey<lbcrypto::DCRTPoly> privateKey, 
                    std::vector<FIDESlib::CKKS::Plaintext>& mask_ln, FIDESlib::CKKS::Plaintext& mask_row,
                    int numSlots, int blockSize, FIDESlib::CKKS::Plaintext& weight, FIDESlib::CKKS::Plaintext& bias, bool bts, const int bStepAcc) {
        bool print = false;

        Context& cc_ = ctxt.cc_;
        ContextData& cc = ctxt.cc;

        auto context = ctxt_cpu->GetCryptoContext();
        
        Ciphertext sum(ctxt.cc_);
        sum.copy(ctxt);

        Accumulate(sum, bStepAcc, 1, blockSize);

        sum.multPt(mask_ln[0]);

        Broadcast(sum, bStepAcc, 1, blockSize);

        FIDESlib::CKKS::Ciphertext var(cc_);

        var.copy(ctxt);
        var.sub(sum);  // ctxt - mean = var
        var.mult(var, var);

        Ciphertext sum_var(ctxt.cc_);
        sum_var.copy(var);
        Accumulate(sum_var, bStepAcc, 1, blockSize);

        sum_var.multPt(mask_ln[1]);
        // sum_var.multPt(mask_ln[0]);
        Broadcast(sum_var, bStepAcc, 1, blockSize);
        // if (bts) Bootstrap(sum_var, numSlots);

        Ciphertext sum_var_x(cc_);
        sum_var_x.copy(sum_var);


        double upper_bound = 100;
        double lower_bound = 0.02;

        sum_var.addScalar( - (upper_bound + lower_bound) / (upper_bound - lower_bound));

        evalFunction(sum_var, cheb_coeff_inv_layernorm, numSlots, -1, 1); 

        // evalFunction(sum_var, cheb_coeff_inv_layernorm_wide, numSlots, -1, 1); 
        if (bts) Bootstrap(sum_var, numSlots);   

        double scale = 2.0 / (upper_bound - lower_bound);
        sum_var_x.multScalar(0.5 / scale);
        NewtonRaphsonInvSqrt(sum_var_x, sum_var, 2);

        ctxt.sub(sum); // ctxt - mean

        Plaintext weight_masked(cc_);
        weight_masked.multPt(weight, mask_row, true);
        ctxt.multPt(weight_masked);
        ctxt.mult(ctxt, sum_var);

        Plaintext bias_masked(cc_);
        bias_masked.multPt(bias, mask_row, true);
        ctxt.addPt(bias_masked);
    }


    void EvalLayerNorm_Matrix(std::vector<std::vector<FIDESlib::CKKS::Ciphertext>>& ctxt, lbcrypto::Ciphertext<lbcrypto::DCRTPoly>& ctxt_cpu, lbcrypto::PrivateKey<lbcrypto::DCRTPoly> privateKey,
                            std::vector<FIDESlib::CKKS::Plaintext>& mask_ln, FIDESlib::CKKS::Plaintext& mask_row,
                            std::vector<std::vector<FIDESlib::CKKS::Plaintext>>& weight,
                            std::vector<std::vector<FIDESlib::CKKS::Plaintext>>& bias, int numSlots, int blockSize,
                            const int bStepAcc, bool bts) {

        for (size_t i = 0; i < ctxt.size(); i++) {
            for (size_t j = 0; j < ctxt[0].size(); j++) {
                EvalLayerNorm(ctxt[i][j], ctxt_cpu, privateKey, mask_ln, mask_row, numSlots, blockSize, weight[i][j], bias[i][j], bts, bStepAcc);
            }
        }
    }



    void evalSqrtTaylor(FIDESlib::CKKS::Ciphertext& x) {
        Context& cc = x.cc_;

        // h = x - 1
        Ciphertext h(cc); h.copy(x);
        h.addScalar(-1.0);

        // h2 = h*h  (ct-ct mult #1)
        Ciphertext h2(cc);
        h2.mult(h, h);          

        // e1 = 1 + 0.5*h   
        Ciphertext e1(cc); e1.copy(h);
        e1.multScalar(0.5);
        e1.addScalar(1.0);

        // e2 = -1/8 + (1/16)*h  
        Ciphertext e2(cc); e2.copy(h);
        e2.multScalar(0.0625);        
        e2.addScalar(-0.125);     

        // prod = h2 * e2 
        Ciphertext prod(cc);
        e2.mult(h2, e2);
        e2.add(e1);
        x.copy(e2);
    }

    void NewtonRaphsonInv(FIDESlib::CKKS::Ciphertext& ctxt, FIDESlib::CKKS::Ciphertext& initial, int num_iter, 
                        FIDESlib::CKKS::Ciphertext& final, lbcrypto::Ciphertext<lbcrypto::DCRTPoly>& ctxt_cpu, lbcrypto::PrivateKey<lbcrypto::DCRTPoly> privateKey) {

        bool print = false;

        FIDESlib::CKKS::Context& cc = ctxt.cc_;
        auto context = ctxt_cpu->GetCryptoContext();    

        FIDESlib::CKKS::Ciphertext ctxt_tmp(cc), ctxt_y(cc), ctxt_z(cc);

        ctxt_y.copy(initial);                 // y
        ctxt_z.copy(ctxt);                    // x
        ctxt_z.mult(initial);           // x.y
        ctxt_z.mult(initial);           // xy^2

        ctxt_tmp.copy(initial);  // y
        ctxt_tmp.add(ctxt_tmp); // 2y

        ctxt_tmp.dropToLevel(ctxt_z.getLevel());

        ctxt_tmp.sub(ctxt_z);  // y' = 2y - xy^2

        for (int iter = 1; iter < num_iter; iter++) {
            ctxt_z.copy(ctxt);                      // x
            ctxt_y.mult(ctxt_tmp, ctxt_tmp);        // y^2
            ctxt_z.mult(ctxt_z, ctxt_y);            // xy^2

            ctxt_tmp.add(ctxt_tmp);                 // 2y
            ctxt_tmp.dropToLevel(ctxt_z.getLevel());

            ctxt_tmp.sub(ctxt_tmp, ctxt_z);         // 2y - xy^2

        }
        initial.copy(ctxt_tmp);
    }


    void NewtonRaphsonInvSqrt(FIDESlib::CKKS::Ciphertext& ctxt,
                FIDESlib::CKKS::Ciphertext& initial,
                int num_iter) {

        FIDESlib::CKKS::Context& cc = ctxt.cc_;


        FIDESlib::CKKS::Ciphertext ctxt_x(cc), ctxt_y(cc);
        FIDESlib::CKKS::Ciphertext ctxt_y_sq(cc), ctxt_y_cu(cc), ctxt_xy_cu(cc), ctxt_tmp1(cc), ctxt_tmp2(cc);

        ctxt_x.copy(ctxt);      // x
        ctxt_y.copy(initial);   // y0

        for (int iter = 0; iter < num_iter; iter++) {
            ctxt_y_sq.copy(ctxt_y);
            ctxt_y_sq.mult(ctxt_y_sq, ctxt_y);             // y^2


            ctxt_xy_cu.copy(ctxt_x);
            ctxt_xy_cu.mult(ctxt_y);                      // xy
            ctxt_xy_cu.dropToLevel(ctxt_y_sq.getLevel());           

            ctxt_xy_cu.mult(ctxt_xy_cu, ctxt_y_sq);        // x * y^3

            ctxt_tmp1.copy(ctxt_y);
            ctxt_tmp1.multScalar(1.5);                                       // 1.5 * y

            // ctxt_tmp2.multScalar(0.5);                                       // 0.5 * x * y^3
            ctxt_tmp1.dropToLevel(ctxt_xy_cu.getLevel());

            ctxt_y.sub(ctxt_tmp1, ctxt_xy_cu);                                // y = 1.5y - 0.5xy^3
        }

        initial.copy(ctxt_y); // return y
    }



    void EvalLayerNorm_DelayedInv(FIDESlib::CKKS::Ciphertext& ctxt, lbcrypto::Ciphertext<lbcrypto::DCRTPoly>& ctxt_cpu, lbcrypto::PrivateKey<lbcrypto::DCRTPoly> privateKey, 
                    std::vector<FIDESlib::CKKS::Plaintext>& mask_ln, FIDESlib::CKKS::Plaintext& mask_row,
                    int numSlots, int blockSize, FIDESlib::CKKS::Plaintext& weight, FIDESlib::CKKS::Plaintext& bias, bool bts, const int bStepAcc, FIDESlib::CKKS::Ciphertext& factor) {
        bool print = false;

        FIDESlib::CKKS::Context& cc = ctxt.cc_;
        auto context = ctxt_cpu->GetCryptoContext();

        Ciphertext sum(ctxt.cc_);
        sum.copy(ctxt);

        Accumulate(sum, bStepAcc, 1, blockSize);

        // sum.multPt(mask_ln[0]);
        
        sum.multPt(mask_ln[0]);

        Broadcast(sum, bStepAcc, 1, blockSize);

        FIDESlib::CKKS::Ciphertext var(cc);

        var.copy(ctxt);
        var.sub(sum);  // ctxt - mean = var
        var.mult(var, var);

        Ciphertext sum_var(ctxt.cc_);
        sum_var.copy(var);
        Accumulate(sum_var, bStepAcc, 1, blockSize);

        sum_var.multPt(mask_ln[0]);
        Broadcast(sum_var, bStepAcc, 1, blockSize);

        // sqrt(csum_var)

        // case 2
        evalFunction(sum_var, cheb_coeff_squareroot_ln_27, numSlots, 0, 100, bts);

        // // dn2
        // evalFunction(sum_var, cheb_coeff_squareroot_ln_59, numSlots, 0, 100, bts);

        // dn3
        // evalFunction(sum_var, cheb_coeff_squareroot_ln_27_large, numSlots, 0, 400, bts);


        if (bts) Bootstrap(sum_var, numSlots); 
        ctxt.sub(sum); // ctxt - mean

        Plaintext weight_masked(cc);
        weight_masked.copy(weight);
        weight_masked.multPt(weight_masked, mask_row, true);
        ctxt.multPt(weight_masked);

        Ciphertext tmp_bias(cc);
        tmp_bias.copy(sum_var); // sqrt(var)

        Plaintext bias_masked(cc);
        bias_masked.copy(bias);
        bias_masked.multPt(bias_masked, mask_row, true);

        tmp_bias.multPt(bias_masked);
        ctxt.add(tmp_bias);

        factor.copy(sum_var);

    }


    void EvalLayerNorm_Matrix_DelayedInv(std::vector<std::vector<FIDESlib::CKKS::Ciphertext>>& ctxt, lbcrypto::Ciphertext<lbcrypto::DCRTPoly>& ctxt_cpu, lbcrypto::PrivateKey<lbcrypto::DCRTPoly> privateKey,
                            std::vector<FIDESlib::CKKS::Plaintext>& mask_ln, FIDESlib::CKKS::Plaintext& mask_row,
                            std::vector<std::vector<FIDESlib::CKKS::Plaintext>>& weight,
                            std::vector<std::vector<FIDESlib::CKKS::Plaintext>>& bias, int numSlots, int blockSize,
                            const int bStepAcc, bool bts, std::vector<std::vector<FIDESlib::CKKS::Ciphertext>>& factor) {

        factor.reserve(ctxt.size());
        for (size_t i = 0; i < ctxt.size(); i++) {
            std::vector<FIDESlib::CKKS::Ciphertext> row;
            row.reserve(ctxt[0].size());
            for (size_t j = 0; j < ctxt[0].size(); j++) {
                FIDESlib::CKKS::Ciphertext scale_factor(ctxt[0][0].cc_);
                EvalLayerNorm_DelayedInv(ctxt[i][j], ctxt_cpu, privateKey, mask_ln, mask_row, numSlots, blockSize, weight[i][j], bias[i][j], bts, bStepAcc, scale_factor);
                row.emplace_back(std::move(scale_factor));
            }
            factor.emplace_back(std::move(row));
        }
    }
}
