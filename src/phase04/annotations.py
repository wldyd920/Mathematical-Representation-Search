"""Manual visual transcription, before the independent PDF text check.
Row indices are zero-based in pdfplumber 0.11.9 with x_tolerance=1.
The ordered observations below are restricted to the contrasts documented in the report.
"""
# Each line is (page, first line, last line, table, required partial header).
BLOCKS = {
    "swish":[(7,36,46,"4/5","Model ResNet WRN DenseNet")],
    "mish":[(7,1,16,"1","Squeeze Net for 23 runs"),(7,28,41,"2","Architecture Mish Swish ReLU")],
    "glu":[(2,32,42,"1","Training Steps 65,536 524,288")],
    "acon":[(6,0,23,"2","meta-ACON")],
    "acon_old":[(6,9,32,"3","meta-ACON")],
    "sat":[(5,23,35,"1","CIFAR-100 Test Set")],
    "gate":[(6,4,21,"2","Perplexity")],
    "linear":[(5,0,13,"1","ETTh1 ETTm1 ETTh2 ETTm2")],
    "norm":[(4,34,52,"1","MSE on new dates and new users"),
            (16,2,19,"5","MSE test1"),(16,24,41,"6","MSE test2"),
            (17,20,37,"9","MSE test1"),(17,42,59,"10","MSE test2")]
}

# Row key, then visually recorded numbers. Preserve original decimal precision.
SWISH = [
    (39,"Softplus","94.6 94.9 94.7 76.0 78.4 83.7"),
    (42,"GELU","94.3 95.5 94.8 74.7 78.0 83.8"),
    (43,"ReLU","93.8 95.3 94.8 74.2 77.8 83.7"),
    (44,"Swish-1","94.7 95.5 94.8 75.1 78.5 83.8")]
MISH_STATS = [(3,"Mish","87.48","0.3967"),(5,"GELU","87.37","0.472"),
              (6,"ReLU","86.66","0.584"),(10,"SoftPlus","83","1.4015"),
              (13,"TanH","82.72","0.5826")]
MISH = [
    ("ResNet-20","92.02 91.71"),("WRN-10-2","86.83 84.56"),("SimpleNet","91.70 91.16"),
    ("Xception Net","88.73 88.38"),("Capsule Net","83.15 82.19"),("Inception ResNet v2","85.21 82.22"),
    ("DenseNet-121","91.27 91.09"),("MobileNet-v2","86.25 86.05"),("ShuffleNet-v1","87.31 87.04"),
    ("Inception v3","91.19 90.84"),("Efficient Net B0","80.73 79.31")]
GLU = [
    (35,"ReLU","1.997 0.005 1.677"),(36,"GELU","1.983 0.005 1.679"),
    (37,"Swish","1.994 0.003 1.683"),(40,"GEGLU","1.942 0.004 1.633"),
    (41,"SwiGLU","1.944 0.010 1.636"),(42,"ReGLU","1.953 0.003 1.645")]
# For both revisions check FLOPs, parameters, top-1 error for each arm.
ACON = [
    ("MobileNetV1 0.25","41M 0.5M 47.6 41M 0.6M 40.9"),
    ("MobileNetV2 0.17","42M 1.4M 52.6 42M 1.9M 46.2"),
    ("ShuffleNetV2 0.5x","41M 1.4M 39.4 41M 1.7M 34.8"),
    ("MobileNetV1 0.75","325M 2.6M 30.2 326M 3.1M 26.4"),
    ("MobileNetV2 1.0","299M 3.5M 27.9 299M 6.0M 25.0"),
    ("ShuffleNetV2 1.5x","299M 3.5M 27.4 299M 3.9M 24.7"),
    ("ResNet-18","1.8G 11.7M 30.3 1.8G 11.9M 28.4"),
    ("ResNet-50","3.9G 25.5M 24.0 3.9G 25.7M 22.0"),
    ("ResNet-101","7.6G 44.4M 22.8 7.6G 44.8M 21.0"),
    ("ResNet-152","11.3G 60.0M 22.3 11.3G 60.5M 20.5")]
V1 = {4:"299M 3.5M 27.9 299M 3.9M 25.0",5:"301M 3.4M 27.4 304M 6.0M 24.7",
      8:"7.3G 44.1M 22.8 7.3G 44.1M 21.1",9:"11.3G 60.0M 22.3 11.3G 60.1M 20.5"}
SAT = [
    (25,"ReLU","67.52 68.61 70.52 70.37 68.36 72.57"),
    (28,"Swish","- - 72.24 69.69 68.03 71.99"),
    (29,"SiLU","70.52 69.97 71.79 70.62 67.10 71.17"),
    (30,"Mish","71.17 70.20 71.65 70.55 67.26 71.59"),
    (31,"GELU","71.02 71.24 72.51 70.56 68.51 72.41"),
    (32,"SGELU","71.80 71.81 73.05 70.38 69.47 73.28"),
    (33,"SSiLU","71.73 71.33 72.82 71.13 68.86 72.32"),
    (34,"SMish","71.62 70.83 72.37 70.86 68.76 71.98")]
SAT_MODELS = ["MobileNet","MobileNet V2","ShuffleNet V2","SqueezeNet","VGG-11","VGG-13"]
GATE = [(9,"GELU",12,"17.58"),(12,"xGELU",12,"17.47"),(14,"GELU",24,"16.05"),
        (16,"xGELU",24,"15.79"),(18,"GELU",48,"14.31"),(20,"xGELU",48,"14.05")]
LINEAR = [(5,"RLinear","0.420 0.370 0.325 0.273"),(6,"PatchTST","0.431 0.366 0.331 0.276"),
          (7,"†PatchTST","0.429 0.371 0.328 0.280")]
# Pairs in columns 3 and 4 (no affine). Table 1 repeats the test2 panel of Table 6.
NORM = {
"5": ["8.52 4.91 8.36 4.09 11.00 7.09 16.70 12.54",
      "1.47 1.46 1.44 1.38 2.22 2.18 2.40 2.33",
      "8.10 8.07 7.52 7.47 8.39 8.36 8.49 8.47"],
"6": ["0.93 0.59 0.92 0.52 1.02 0.67 1.23 0.87",
      "1.31 1.30 1.28 1.23 1.97 1.94 2.13 2.06",
      "7.30 7.27 6.77 6.72 8.13 8.09 8.29 8.26"],
"9": ["45.01 22.04 17.00 11.18 16.04 8.89 21.09 14.54",
      "3.83 3.74 3.00 2.94 2.93 2.93 3.09 3.12",
      "13.28 13.36 10.51 10.43 9.43 9.29 9.50 9.38"],
"10":["2.74 1.49 1.43 0.96 1.29 0.83 1.43 1.02",
      "3.44 3.36 2.69 2.63 2.61 2.61 2.73 2.75",
      "12.01 12.08 9.45 9.38 9.08 8.94 9.22 9.09"]}
