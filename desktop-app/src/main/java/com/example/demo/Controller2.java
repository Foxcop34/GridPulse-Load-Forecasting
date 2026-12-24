package com.example.demo;

import javafx.fxml.FXML;
import javafx.scene.chart.AreaChart;
import javafx.scene.control.Label;
import javafx.scene.control.TableColumn;
import javafx.scene.control.TableView;
import javafx.scene.control.Button;

import javafx.collections.FXCollections;
import javafx.collections.ObservableList;
import java.io.IOException;
import javafx.scene.control.cell.PropertyValueFactory;
import org.apache.commons.csv.CSVFormat;
import org.apache.commons.csv.CSVParser;
import org.apache.commons.csv.CSVRecord;

import java.io.FileReader;
import java.io.Reader;

import javafx.scene.chart.XYChart;

import javafx.fxml.FXMLLoader;
import javafx.scene.Parent;
import javafx.scene.Scene;
import javafx.stage.Stage;
import javafx.scene.Node;
import java.text.DecimalFormat;

import java.io.BufferedReader;
import java.io.FileReader;
import java.io.IOException;


import javafx.event.ActionEvent;

public class Controller2 {

    @FXML
    private Label amount;

    @FXML
    private Label label;

    @FXML
    private Button Button;

    @FXML
    private AreaChart<String, Double> chart;

    @FXML
    private TableView<CSVData> Datadaoru;

    @FXML
    private TableColumn<CSVData, String> Column1;

    @FXML
    private TableColumn<CSVData, Double> Column2;

    @FXML
    public void next(javafx.event.ActionEvent actionEvent) {
    }

    public void initialize() {
        // 绑定 TableColumn 与 Employee 类的属性
        Column1.setCellValueFactory(new PropertyValueFactory<>("time"));
        Column2.setCellValueFactory(new PropertyValueFactory<>("power1"));
        // 绑定其他列和属性
        TableColumn<CSVData, String> Column1 = new TableColumn<>("time");
        TableColumn<CSVData, String> Column2 = new TableColumn<>("power1");
        // 加载数据到 TableView 的数据模型
        ObservableList<CSVData> data = getDataFromCSV();
        Datadaoru.setItems(data);

        double totalPower = 0;
        for (CSVData point : data) {
            totalPower += point.getPower1();
        }

        // 设置小数点后的位数
        DecimalFormat decimalFormat = new DecimalFormat("#.00");

        // 将 totalPower 格式化为字符串
        String formattedTotalPower = decimalFormat.format(totalPower);

        // 在 Label 中显示总和
        label.setText(formattedTotalPower);


        // 创建AreaChart的数据序列
        XYChart.Series<String, Double> series = new XYChart.Series<>();
        series.setName("电力负荷预测量");
        // 将TableView中的数据添加到AreaChart的数据序列中
        for (CSVData point : data) {
            series.getData().add(new XYChart.Data<>(point.getXValue(), point.getYValue()));
        }
        // 设置AreaChart的数据序列
        chart.getData().addAll(series);
    }



    private ObservableList<CSVData> getDataFromCSV() {


        ObservableList<CSVData> data = FXCollections.observableArrayList();

        // 从 CSV 文件中读取数据并加载到数据集合中
        try (Reader reader = new FileReader("../data/outputs/showit.csv");
             CSVParser csvParser = new CSVParser(reader, CSVFormat.DEFAULT.withHeader())) {

            for (CSVRecord csvRecord : csvParser) {
                String time = csvRecord.get("Time");
                double power1 = Double.parseDouble(csvRecord.get("Power1"));
                data.add(new CSVData(time, power1));
            }
        } catch (IOException e) {
            e.printStackTrace();
        }

        return data;
    }

    @FXML
    private void handleButtonClick(ActionEvent event) throws IOException {
        Parent secondPage = FXMLLoader.load(getClass().getResource("page3.fxml"));
        Scene scene = new Scene(secondPage);
        Stage stage = (Stage) ((Node) event.getSource()).getScene().getWindow();
        stage.setScene(scene);
        stage.show();
    }
}