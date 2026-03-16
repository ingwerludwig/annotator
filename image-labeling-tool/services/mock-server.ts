// A mock server to generate image annotation payloads.
import type { ImageAnnotation, ApiImagePayload, ApiBoundingBoxTuple } from '../types';

// In-memory "database" to store annotations by labeler name
const mockDatabase: { [labelerName: string]: ImageAnnotation[] } = {};


const MOCK_CLASSES = {
  'cls_1': 'idle bucket',
  'cls_2': 'touched bucket',
  'cls_3': 'person',
  'cls_4': 'vehicle',
  'cls_5': 'traffic light',
  'cls_6': 'stop sign'
};

const getRandomNumber = (min: number, max: number): number => {
    return Math.random() * (max - min) + min;
}

const generateMockBoundingBox = (classLabels: string[]): ApiBoundingBoxTuple => {
    const randomClassLabel = classLabels[Math.floor(Math.random() * classLabels.length)];
    // Ensure boxes are not too small or too large
    const width = getRandomNumber(0.1, 0.4);
    const height = getRandomNumber(0.1, 0.4);
    // Ensure boxes are within the image boundaries
    const cx = getRandomNumber(width / 2, 1 - width / 2);
    const cy = getRandomNumber(height / 2, 1 - height / 2);

    return [randomClassLabel, cx, cy, width, height];
};

const generateMockPayload = (index: number): ApiImagePayload => {
  const imageId = `mock_img_${Date.now()}_${index}`;
  const imageUrl = `https://picsum.photos/seed/${imageId}/1280/720`;
  
  const classes = MOCK_CLASSES;
  const classLabels = Object.keys(classes);

  const numBoxes = Math.floor(getRandomNumber(1, 8)); // 1 to 7 boxes
  const defaultBbox = Array.from({ length: numBoxes }, () => generateMockBoundingBox(classLabels));

  return {
    image_id: imageId,
    image_url: imageUrl,
    classes: classes,
    default_bbox: defaultBbox,
    labeler_bbox: [], // As requested, this is empty
  };
};

export const generateMockBatch = (batchSize: number): ApiImagePayload[] => {
  return Array.from({ length: batchSize }, (_, i) => generateMockPayload(i));
};

// --- Stateful Mock DB Functions ---

export const storeAnnotationsInMockDb = (labelerName: string, annotations: ImageAnnotation[]) => {
  console.log(`[Mock DB] Storing annotations for ${labelerName}`);

  // We only care about images that have been labeled.
  const labeledAnnotationsInBatch = annotations.filter(a => a.boxes.length > 0);
  if (labeledAnnotationsInBatch.length === 0) {
    console.log('[Mock DB] No labeled images in this batch to save.');
    return;
  }

  const newImageIds = new Set(labeledAnnotationsInBatch.map(a => a.id));
  const existingAnnotations = mockDatabase[labelerName] || [];

  // Filter out any old versions of the images we are about to save.
  const annotationsFromOtherBatches = existingAnnotations.filter(a => !newImageIds.has(a.id));
  
  // Combine the old data with the new, updated data.
  mockDatabase[labelerName] = [...annotationsFromOtherBatches, ...labeledAnnotationsInBatch];
  console.log(`[Mock DB] ${labelerName} now has ${mockDatabase[labelerName].length} total saved annotations.`);
};

export const retrieveAnnotationsFromMockDb = (labelerName: string): ImageAnnotation[] => {
  return mockDatabase[labelerName] || [];
};