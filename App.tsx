import { useEffect, useState } from "react";
import { StatusBar } from "expo-status-bar";
import {
  StyleSheet,
  Text,
  View,
  Image,
  TouchableOpacity,
  ActivityIndicator,
  SafeAreaView,
  Alert,
} from "react-native";
import * as ImagePicker from "expo-image-picker";
import {
  loadModel,
  classifyImage,
  DetectionResult,
} from "./src/utils/modelInference";

export default function App() {
  const [imageUri, setImageUri] = useState<string | null>(null);
  const [result, setResult] = useState<DetectionResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [modelReady, setModelReady] = useState(false);
  const [modelLoading, setModelLoading] = useState(true);

  useEffect(() => {
    loadModel()
      .then(() => {
        setModelReady(true);
        setModelLoading(false);
      })
      .catch((err) => {
        setModelLoading(false);
        Alert.alert("Error", "Failed to load AI model: " + err.message);
      });
  }, []);

  const pickImage = async () => {
    const permission = await ImagePicker.requestMediaLibraryPermissionsAsync();
    if (!permission.granted) {
      Alert.alert(
        "Permission Required",
        "Please allow access to your photo library."
      );
      return;
    }

    const pickerResult = await ImagePicker.launchImageLibraryAsync({
      mediaTypes: ["images"],
      quality: 1,
    });

    if (!pickerResult.canceled && pickerResult.assets[0]) {
      handleImage(pickerResult.assets[0].uri);
    }
  };

  const takePhoto = async () => {
    const permission = await ImagePicker.requestCameraPermissionsAsync();
    if (!permission.granted) {
      Alert.alert(
        "Permission Required",
        "Please allow access to your camera."
      );
      return;
    }

    const pickerResult = await ImagePicker.launchCameraAsync({
      quality: 1,
    });

    if (!pickerResult.canceled && pickerResult.assets[0]) {
      handleImage(pickerResult.assets[0].uri);
    }
  };

  const handleImage = async (uri: string) => {
    setImageUri(uri);
    setResult(null);
    setLoading(true);

    try {
      const detection = await classifyImage(uri);
      setResult(detection);
    } catch (err: any) {
      Alert.alert("Analysis Error", err.message);
    } finally {
      setLoading(false);
    }
  };

  const getResultColor = () => {
    if (!result) return "#666";
    return result.label === "Real" ? "#2ecc71" : "#e74c3c";
  };

  return (
    <SafeAreaView style={styles.container}>
      <StatusBar style="dark" />

      <Text style={styles.title}>AI Image Detector</Text>
      <Text style={styles.subtitle}>
        Detect if an image is AI-generated or real
      </Text>

      {/* Image Preview */}
      <View style={styles.imageContainer}>
        {imageUri ? (
          <Image source={{ uri: imageUri }} style={styles.image} />
        ) : (
          <View style={styles.placeholder}>
            <Text style={styles.placeholderText}>No image selected</Text>
          </View>
        )}
      </View>

      {/* Result Display */}
      {loading && (
        <View style={styles.resultContainer}>
          <ActivityIndicator size="large" color="#007AFF" />
          <Text style={styles.loadingText}>Analyzing image...</Text>
        </View>
      )}

      {result && !loading && (
        <View style={styles.resultContainer}>
          <Text style={[styles.resultLabel, { color: getResultColor() }]}>
            {result.label}
          </Text>
          <Text style={styles.confidence}>
            Confidence: {result.confidence}%
          </Text>
        </View>
      )}

      {/* Buttons */}
      <View style={styles.buttonRow}>
        <TouchableOpacity
          style={[styles.button, !modelReady && styles.buttonDisabled]}
          onPress={takePhoto}
          disabled={!modelReady || loading}
        >
          <Text style={styles.buttonText}>Take Photo</Text>
        </TouchableOpacity>

        <TouchableOpacity
          style={[styles.button, !modelReady && styles.buttonDisabled]}
          onPress={pickImage}
          disabled={!modelReady || loading}
        >
          <Text style={styles.buttonText}>Choose Image</Text>
        </TouchableOpacity>
      </View>

      {modelLoading && (
        <View style={styles.modelStatus}>
          <ActivityIndicator size="small" color="#999" />
          <Text style={styles.modelStatusText}>Loading AI model...</Text>
        </View>
      )}
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: "#f8f9fa",
    alignItems: "center",
    paddingTop: 60,
    paddingHorizontal: 20,
  },
  title: {
    fontSize: 28,
    fontWeight: "bold",
    color: "#1a1a2e",
  },
  subtitle: {
    fontSize: 14,
    color: "#666",
    marginTop: 4,
    marginBottom: 24,
  },
  imageContainer: {
    width: "100%",
    aspectRatio: 1,
    maxHeight: 320,
    borderRadius: 16,
    overflow: "hidden",
    backgroundColor: "#e9ecef",
    marginBottom: 20,
  },
  image: {
    width: "100%",
    height: "100%",
    resizeMode: "cover",
  },
  placeholder: {
    flex: 1,
    justifyContent: "center",
    alignItems: "center",
  },
  placeholderText: {
    fontSize: 16,
    color: "#adb5bd",
  },
  resultContainer: {
    alignItems: "center",
    marginBottom: 20,
    minHeight: 60,
  },
  resultLabel: {
    fontSize: 32,
    fontWeight: "bold",
  },
  confidence: {
    fontSize: 18,
    color: "#495057",
    marginTop: 4,
  },
  loadingText: {
    marginTop: 8,
    fontSize: 16,
    color: "#666",
  },
  buttonRow: {
    flexDirection: "row",
    gap: 12,
  },
  button: {
    flex: 1,
    backgroundColor: "#007AFF",
    paddingVertical: 14,
    borderRadius: 12,
    alignItems: "center",
  },
  buttonDisabled: {
    backgroundColor: "#a0c4ff",
  },
  buttonText: {
    color: "#fff",
    fontSize: 16,
    fontWeight: "600",
  },
  modelStatus: {
    flexDirection: "row",
    alignItems: "center",
    marginTop: 16,
    gap: 8,
  },
  modelStatusText: {
    fontSize: 13,
    color: "#999",
  },
});
