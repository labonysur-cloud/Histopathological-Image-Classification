export interface ClassMeta {
  id: string;
  label: string;
  organ: 'Colon' | 'Lung';
  category: 'Malignant' | 'Benign';
  risk: 'High' | 'Low';
  description: string;
  accent: string;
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
    label: 'Colon Adenocarcinoma',
    organ: 'Colon',
    category: 'Malignant',
    risk: 'High',
    description: 'Malignant glandular epithelial tumor of the colon.',
    accent: '#f43f5e',
  },
  colon_n: {
    id: 'colon_n',
    label: 'Benign Colon Tissue',
    organ: 'Colon',
    category: 'Benign',
    risk: 'Low',
    description: 'Normal, healthy colon histopathological tissue.',
    accent: '#10b981',
  },
  lung_aca: {
    id: 'lung_aca',
    label: 'Lung Adenocarcinoma',
    organ: 'Lung',
    category: 'Malignant',
    risk: 'High',
    description: 'Malignant lung tumor showing glandular differentiation.',
    accent: '#fb923c',
  },
  lung_n: {
    id: 'lung_n',
    label: 'Benign Lung Tissue',
    organ: 'Lung',
    category: 'Benign',
    risk: 'Low',
    description: 'Normal, healthy lung histopathological tissue.',
    accent: '#14b8a6',
  },
  lung_scc: {
    id: 'lung_scc',
    label: 'Lung Squamous Cell Carcinoma',
    organ: 'Lung',
    category: 'Malignant',
    risk: 'High',
    description: 'Malignant lung tumor arising from squamous epithelial cells.',
    accent: '#e11d48',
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
  highlight?: boolean;
}

export const BENCHMARK_ROWS: BenchmarkRow[] = [
  {
    model: 'RGB Soft-Voting Ensemble (5 models)',
    mode: 'RGB',
    stage: 'Ensemble',
    testAcc: 0.9782,
    macroPrecision: 0.9786,
    macroRecall: 0.9785,
    macroF1: 0.9782,
    valLoss: null,
    valAcc: null,
    highlight: true,
  },
  {
    model: 'ResNet50 (Live Web Model)',
    mode: 'RGB',
    stage: 'Fine-tuned',
    testAcc: 0.9765,
    macroPrecision: 0.9765,
    macroRecall: 0.9767,
    macroF1: 0.9766,
    valLoss: 0.2516,
    valAcc: 0.9885,
    highlight: true,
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
  },
];

export interface PerClassRow {
  classId: string;
  support: number;
  resnetF1: number;
  resnetPrecision: number;
  resnetRecall: number;
  ensembleF1: number;
}

export const PER_CLASS_ROWS: PerClassRow[] = [
  { classId: 'colon_aca', support: 735, resnetPrecision: 1.0, resnetRecall: 0.9973, resnetF1: 0.9986, ensembleF1: 0.9993 },
  { classId: 'colon_n', support: 677, resnetPrecision: 0.9971, resnetRecall: 1.0, resnetF1: 0.9985, ensembleF1: 0.9993 },
  { classId: 'lung_n', support: 719, resnetPrecision: 0.9809, resnetRecall: 1.0, resnetF1: 0.9904, ensembleF1: 0.9897 },
  { classId: 'lung_scc', support: 714, resnetPrecision: 0.9549, resnetRecall: 0.9496, resnetF1: 0.9522, ensembleF1: 0.9575 },
  { classId: 'lung_aca', support: 728, resnetPrecision: 0.9499, resnetRecall: 0.9368, resnetF1: 0.9433, ensembleF1: 0.9454 },
];

export interface FigureItem {
  id: string;
  title: string;
  group: 'Confusion Matrix' | 'Training Curves' | 'Grad-CAM (Kaggle)';
  src: string;
  caption: string;
}

export const FIGURES: FigureItem[] = [
  {
    id: 'cm-ensemble',
    title: 'RGB Soft-Voting Ensemble',
    group: 'Confusion Matrix',
    src: '/figures/confusion_matrix_rgb_ensemble.png',
    caption: 'Test accuracy 97.82% (78 errors / 3,573 images).',
  },
  {
    id: 'cm-resnet-ft',
    title: 'ResNet50 (Fine-tuned)',
    group: 'Confusion Matrix',
    src: '/figures/confusion_matrix_resnet50_rgb_finetuned.png',
    caption: 'Selected live web model — 97.65% test accuracy (84 errors).',
  },
  {
    id: 'cm-densenet',
    title: 'DenseNet121 (Frozen)',
    group: 'Confusion Matrix',
    src: '/figures/confusion_matrix_densenet121_rgb.png',
    caption: '97.40% test accuracy on untouched split.',
  },
  {
    id: 'cm-effnet-rgb',
    title: 'EfficientNetB0 RGB (Frozen)',
    group: 'Confusion Matrix',
    src: '/figures/confusion_matrix_efficientnetb0_rgb.png',
    caption: '96.95% test accuracy on RGB tiles.',
  },
  {
    id: 'cm-effnet-otsu',
    title: 'EfficientNetB0 OTSU (Ablation)',
    group: 'Confusion Matrix',
    src: '/figures/confusion_matrix_efficientnetb0_otsu.png',
    caption: '85.45% test accuracy — shows RGB retains critical staining cues.',
  },
  {
    id: 'curve-resnet-ft',
    title: 'ResNet50 Fine-Tuning Curves',
    group: 'Training Curves',
    src: '/figures/training_curves_resnet50_rgb_finetuned.png',
    caption: 'Stage 1 frozen head + Stage 2 fine-tuning convergence.',
  },
  {
    id: 'curve-densenet',
    title: 'DenseNet121 Curves',
    group: 'Training Curves',
    src: '/figures/training_curves_densenet121_rgb.png',
    caption: 'Frozen backbone training & validation curves.',
  },
  {
    id: 'curve-effnet-rgb',
    title: 'EfficientNetB0 RGB Curves',
    group: 'Training Curves',
    src: '/figures/training_curves_efficientnetb0_rgb.png',
    caption: 'Frozen backbone training & validation curves.',
  },
  {
    id: 'gc-colon-aca',
    title: 'Grad-CAM: colon_aca',
    group: 'Grad-CAM (Kaggle)',
    src: '/figures/gradcam_colon_aca.png',
    caption: 'Representative attention map for colon adenocarcinoma.',
  },
  {
    id: 'gc-colon-n',
    title: 'Grad-CAM: colon_n',
    group: 'Grad-CAM (Kaggle)',
    src: '/figures/gradcam_colon_n.png',
    caption: 'Representative attention map for benign colon tissue.',
  },
  {
    id: 'gc-lung-aca',
    title: 'Grad-CAM: lung_aca',
    group: 'Grad-CAM (Kaggle)',
    src: '/figures/gradcam_lung_aca.png',
    caption: 'Representative attention map for lung adenocarcinoma.',
  },
  {
    id: 'gc-lung-n',
    title: 'Grad-CAM: lung_n',
    group: 'Grad-CAM (Kaggle)',
    src: '/figures/gradcam_lung_n.png',
    caption: 'Representative attention map for benign lung tissue.',
  },
  {
    id: 'gc-lung-scc',
    title: 'Grad-CAM: lung_scc',
    group: 'Grad-CAM (Kaggle)',
    src: '/figures/gradcam_lung_scc.png',
    caption: 'Representative attention map for lung squamous cell carcinoma.',
  },
];

export const REPO_URL =
  'https://github.com/labonysur-cloud/Histopathological-Image-Classification';
