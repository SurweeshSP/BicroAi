// dataset.h
#pragma once
#include <torch/torch.h>
#include <opencv2/opencv.hpp>
#include <tinyxml2.h>
#include <glob.h>
#include <iostream>

struct Detection {
    std::string label;
    float xmin, ymin, xmax, ymax;
};

class EMDS7Dataset : public torch::data::datasets::Dataset<EMDS7Dataset> {
    std::vector<std::string> img_paths;
    std::vector<std::string> xml_paths;

public:
    EMDS7Dataset(const std::string& img_dir, const std::string& xml_dir) {
        // Collect image paths
        glob_t glob_result;
        glob((img_dir + "/*.png").c_str(), GLOB_TILDE, NULL, &glob_result);
        for (unsigned int i = 0; i < glob_result.gl_pathc; ++i)
            img_paths.push_back(std::string(glob_result.gl_pathv[i]));
        globfree(&glob_result);

        // Collect xml paths
        glob((xml_dir + "/*.xml").c_str(), GLOB_TILDE, NULL, &glob_result);
        for (unsigned int i = 0; i < glob_result.gl_pathc; ++i)
            xml_paths.push_back(std::string(glob_result.gl_pathv[i]));
        globfree(&glob_result);
    }

    torch::data::Example<> get(size_t index) override {
        cv::Mat img = cv::imread(img_paths[index]);
        cv::resize(img, img, cv::Size(224, 224)); // resize for ResNet

        // Convert to tensor
        torch::Tensor img_tensor = torch::from_blob(img.data, {img.rows, img.cols, 3}, torch::kByte);
        img_tensor = img_tensor.permute({2, 0, 1}); // HWC -> CHW
        img_tensor = img_tensor.to(torch::kFloat) / 255.0;

        // Parse XML for detection
        std::string xml_file = xml_paths[index];
        std::vector<Detection> detections;
        tinyxml2::XMLDocument doc;
        doc.LoadFile(xml_file.c_str());
        auto root = doc.FirstChildElement("annotation");
        for (auto obj = root->FirstChildElement("object"); obj != NULL; obj = obj->NextSiblingElement("object")) {
            Detection d;
            d.label = obj->FirstChildElement("name")->GetText();
            auto bbox = obj->FirstChildElement("bndbox");
            d.xmin = std::stof(bbox->FirstChildElement("xmin")->GetText());
            d.ymin = std::stof(bbox->FirstChildElement("ymin")->GetText());
            d.xmax = std::stof(bbox->FirstChildElement("xmax")->GetText());
            d.ymax = std::stof(bbox->FirstChildElement("ymax")->GetText());
            detections.push_back(d);
        }

        // For now, return image and dummy label (you’ll adapt YOLO later)
        return {img_tensor.clone(), torch::tensor({(int)index})};
    }

    torch::optional<size_t> size() const override {
        return img_paths.size();
    }
};
