export interface ClassMeta {
  id: string;
  label: string;
  organ: 'Colon' | 'Lung';
  category: 'Malignant' | 'Benign';
  description: string;
  color: string;
}

export const CLASS_NAMES = [
  'colon_aca',
  'colon_n',
  'lung_aca',
  'lung_n',
  'lung_scc',
] as const;

export const CLASS_INFO: Record<string, ClassMeta> = {
  colon_aca: {
    id: 'colon_aca',
    label: 'Colon adenocarcinoma',
    organ: 'Colon',
    category: 'Malignant',
    description: 'Malignant glandular epithelial tumor of the colon.',
    color: '#B84A62',
  },
  colon_n: {
    id: 'colon_n',
    label: 'Benign colon tissue',
    organ: 'Colon',
    category: 'Benign',
    description: 'Normal, non-malignant colon histopathological architecture.',
    color: '#1E6B5C',
  },
  lung_aca: {
    id: 'lung_aca',
    label: 'Lung adenocarcinoma',
    organ: 'Lung',
    category: 'Malignant',
    description: 'Malignant lung tumor exhibiting glandular differentiation.',
    color: '#C05A45',
  },
  lung_n: {
    id: 'lung_n',
    label: 'Benign lung tissue',
    organ: 'Lung',
    category: 'Benign',
    description: 'Normal, non-malignant lung alveolar and parenchymal tissue.',
    color: '#2A7B6F',
  },
  lung_scc: {
    id: 'lung_scc',
    label: 'Lung squamous cell carcinoma',
    organ: 'Lung',
    category: 'Malignant',
    description: 'Malignant lung tumor arising from squamous epithelial cells.',
    color: '#9E3A54',
  },
};

export interface BenchmarkRow {
  model: string;
  mode: string;
  stage: string;
  testAcc: number;
  macroPrecision: number;
  macroRecall: number;
  macroF1: number;
  valLoss: number | null;
  valAcc: number | null;
  note?: string;
  emphasis?: boolean;
}

export const BENCHMARK_ROWS: BenchmarkRow[] = [
  {
    model: 'Soft-voting ensemble (5 RGB models)',
    mode: 'RGB',
    stage: 'Ensemble',
    testAcc: 0.9782,
    macroPrecision: 0.9786,
    macroRecall: 0.9785,
    macroF1: 0.9782,
    valLoss: null,
    valAcc: null,
    note: '78 errors / 3,573',
    emphasis: true,
  },
  {
    model: 'ResNet50',
    mode: 'RGB',
    stage: 'Fine-tuned',
    testAcc: 0.9765,
    macroPrecision: 0.9765,
    macroRecall: 0.9767,
    macroF1: 0.9766,
    valLoss: 0.2516,
    valAcc: 0.9885,
    note: 'Live web model · 84 errors',
    emphasis: true,
  },
  {
    model: 'DenseNet121',
    mode: 'RGB',
    stage: 'Frozen',
    testAcc: 0.974,
    macroPrecision: 0.9742,
    macroRecall: 0.9742,
    macroF1: 0.9741,
    valLoss: 0.3305,
    valAcc: 0.9655,
  },
  {
    model: 'EfficientNetB0',
    mode: 'RGB',
    stage: 'Frozen',
    testAcc: 0.9695,
    macroPrecision: 0.9701,
    macroRecall: 0.9699,
    macroF1: 0.9694,
    valLoss: 0.3129,
    valAcc: 0.9717,
  },
  {
    model: 'ResNet50',
    mode: 'RGB',
    stage: 'Frozen',
    testAcc: 0.9647,
    macroPrecision: 0.9655,
    macroRecall: 0.965,
    macroF1: 0.9649,
    valLoss: 0.2873,
    valAcc: 0.978,
  },
  {
    model: 'MobileNetV2',
    mode: 'RGB',
    stage: 'Frozen',
    testAcc: 0.9589,
    macroPrecision: 0.9591,
    macroRecall: 0.9593,
    macroF1: 0.9592,
    valLoss: 0.3106,
    valAcc: 0.9691,
  },
  {
    model: 'VGG16',
    mode: 'RGB',
    stage: 'Frozen',
    testAcc: 0.9563,
    macroPrecision: 0.9564,
    macroRecall: 0.9569,
    macroF1: 0.9561,
    valLoss: 0.3531,
    valAcc: 0.9628,
  },
  {
    model: 'EfficientNetB0',
    mode: 'OTSU',
    stage: 'Frozen',
    testAcc: 0.8545,
    macroPrecision: 0.8634,
    macroRecall: 0.8561,
    macroF1: 0.855,
    valLoss: 0.5186,
    valAcc: 0.8744,
    note: 'Ablation baseline',
  },
];

export interface PerClassRow {
  classId: string;
  support: number;
  resnetPrecision: number;
  resnetRecall: number;
  resnetF1: number;
  ensembleF1: number;
}

export const PER_CLASS_ROWS: PerClassRow[] = [
  { classId: 'colon_aca', support: 735, resnetPrecision: 1.0, resnetRecall: 0.9973, resnetF1: 0.9986, ensembleF1: 0.9993 },
  { classId: 'colon_n', support: 677, resnetPrecision: 0.9971, resnetRecall: 1.0, resnetF1: 0.9985, ensembleF1: 0.9993 },
  { classId: 'lung_n', support: 719, resnetPrecision: 0.9809, resnetRecall: 1.0, resnetF1: 0.9904, ensembleF1: 0.9897 },
  { classId: 'lung_scc', support: 714, resnetPrecision: 0.9549, resnetRecall: 0.9496, resnetF1: 0.9522, ensembleF1: 0.9575 },
  { classId: 'lung_aca', support: 728, resnetPrecision: 0.9499, resnetRecall: 0.9368, resnetF1: 0.9433, ensembleF1: 0.9454 },
];

export const ONNX_PARITY_ROWS = [
  {
    artifact: 'best_model.keras',
    size: '219.25 MB',
    maxDiff: '—',
    role: 'Original Kaggle checkpoint (includes optimizer state)',
  },
  {
    artifact: 'model_fp32.onnx',
    size: '91.73 MB',
    maxDiff: '1.49e-07',
    role: 'Full-precision dual-output validation graph',
  },
  {
    artifact: 'model_fp16.onnx',
    size: '46.90 MB',
    maxDiff: '9.72e-05',
    role: 'Deployed web model (4.7× smaller; classifier head kept in FP32)',
  },
  {
    artifact: 'gradcam_head.bin',
    size: '2.01 MB',
    maxDiff: '6.51e-05',
    role: 'Packed Dense(256)+Dense(5) weights for exact analytical Grad-CAM',
  },
];

export interface FigureItem {
  id: string;
  title: string;
  group: 'Confusion Matrix' | 'Training Curves' | 'Grad-CAM';
  src: string;
  caption: string;
}

export const FIGURES: FigureItem[] = [
  {
    id: 'cm-ensemble',
    title: 'RGB soft-voting ensemble',
    group: 'Confusion Matrix',
    src: '/figures/confusion_matrix_rgb_ensemble.png',
    caption: 'Test accuracy 97.82% — 78 misclassifications across 3,573 tiles.',
  },
  {
    id: 'cm-resnet-ft',
    title: 'ResNet50 (fine-tuned)',
    group: 'Confusion Matrix',
    src: '/figures/confusion_matrix_resnet50_rgb_finetuned.png',
    caption: 'Live web model — 97.65% test accuracy (84 misclassifications).',
  },
  {
    id: 'cm-densenet',
    title: 'DenseNet121 (frozen)',
    group: 'Confusion Matrix',
    src: '/figures/confusion_matrix_densenet121_rgb.png',
    caption: 'Strongest frozen RGB baseline at 97.40% test accuracy.',
  },
  {
    id: 'cm-effnet-rgb',
    title: 'EfficientNetB0 RGB (frozen)',
    group: 'Confusion Matrix',
    src: '/figures/confusion_matrix_efficientnetb0_rgb.png',
    caption: '96.95% test accuracy using full H&E color staining.',
  },
  {
    id: 'cm-effnet-otsu',
    title: 'EfficientNetB0 Otsu (ablation)',
    group: 'Confusion Matrix',
    src: '/figures/confusion_matrix_efficientnetb0_otsu.png',
    caption: '85.45% test accuracy — binarization discards diagnostic stain cues.',
  },
  {
    id: 'curve-resnet-ft',
    title: 'ResNet50 fine-tuning curves',
    group: 'Training Curves',
    src: '/figures/training_curves_resnet50_rgb_finetuned.png',
    caption: 'Stage 1 frozen head followed by Stage 2 controlled fine-tuning.',
  },
  {
    id: 'curve-densenet',
    title: 'DenseNet121 curves',
    group: 'Training Curves',
    src: '/figures/training_curves_densenet121_rgb.png',
    caption: 'Frozen backbone training and validation loss/accuracy.',
  },
  {
    id: 'curve-effnet-rgb',
    title: 'EfficientNetB0 RGB curves',
    group: 'Training Curves',
    src: '/figures/training_curves_efficientnetb0_rgb.png',
    caption: 'Frozen backbone convergence on RGB tiles.',
  },
  {
    id: 'gc-colon-aca',
    title: 'colon_aca',
    group: 'Grad-CAM',
    src: '/figures/gradcam_colon_aca.png',
    caption: 'Representative attention map for colon adenocarcinoma.',
  },
  {
    id: 'gc-colon-n',
    title: 'colon_n',
    group: 'Grad-CAM',
    src: '/figures/gradcam_colon_n.png',
    caption: 'Representative attention map for benign colon tissue.',
  },
  {
    id: 'gc-lung-aca',
    title: 'lung_aca',
    group: 'Grad-CAM',
    src: '/figures/gradcam_lung_aca.png',
    caption: 'Representative attention map for lung adenocarcinoma.',
  },
  {
    id: 'gc-lung-n',
    title: 'lung_n',
    group: 'Grad-CAM',
    src: '/figures/gradcam_lung_n.png',
    caption: 'Representative attention map for benign lung tissue.',
  },
  {
    id: 'gc-lung-scc',
    title: 'lung_scc',
    group: 'Grad-CAM',
    src: '/figures/gradcam_lung_scc.png',
    caption: 'Representative attention map for lung squamous cell carcinoma.',
  },
];

export const REPO_URL =
  'https://github.com/labonysur-cloud/Histopathological-Image-Classification';
export const HF_MODEL_URL =
  'https://huggingface.co/Labony/histopathology-resnet50-onnx';
export const DATASET_URL =
  'https://www.kaggle.com/datasets/andrewmvd/lung-and-colon-cancer-histopathological-images';
