package com.example.demo;


import com.opencsv.exceptions.CsvValidationException;
import javafx.collections.FXCollections;
import javafx.collections.ObservableList;
import javafx.fxml.FXML;
import javafx.scene.chart.AreaChart;
import javafx.scene.chart.XYChart;
import javafx.scene.control.*;

import java.io.*;
import java.time.LocalDate;

import javafx.scene.control.Button;
import javafx.scene.control.DatePicker;
import javafx.scene.control.Label;
import javafx.scene.control.cell.PropertyValueFactory;
import org.apache.commons.csv.CSVFormat;
import org.apache.commons.csv.CSVParser;
import org.apache.commons.csv.CSVPrinter;
import org.apache.commons.csv.CSVRecord;

import java.time.LocalDateTime;
import java.time.LocalTime;
import java.time.format.DateTimeFormatter;
import java.util.*;

import com.opencsv.CSVReader;

import com.opencsv.CSVWriter;

import java.io.FileReader;
import java.io.IOException;
import java.util.List;
import javafx.event.ActionEvent;

import javafx.stage.Stage;
import javafx.scene.Scene;
import javafx.scene.layout.StackPane;
public class Controller3 {

    @FXML
    private TableView<power> Datadaoru;

    @FXML
    private TableColumn<power, String> Column1;
    @FXML
    private TableColumn<power, Double> Column2;

    @FXML
    private DatePicker DatePickerkaishi1;

    @FXML
    private Label dateLable1;
    @FXML
    private DatePicker DatePickerjieshu2;

    @FXML
    private Label dateLable2;

    @FXML
    private Button ToggleChartButton;

    public Controller3() throws IOException {
    }

    @FXML
    private AreaChart<String, Number> areaChart;


    @FXML
    private void endDatePicked() {
        isEndPickerChoosed = true;
        LocalDate selectedDate1 = DatePickerjieshu2.getValue();
        dateLable2.setText(selectedDate1.toString());
        method2();
        method3();

    }

    @FXML
    private void startDatePicked() {
        isStartPickerChoosed = true;
        LocalDate selectedDate = DatePickerkaishi1.getValue();
        dateLable1.setText(selectedDate.toString());
        method2();
        method3();
    }

    String sourceFilePath = "../data/outputs/showit.csv";
    String powerFilePath = "../data/outputs/showit.csv";
    String filteredFilePath = "../data/outputs/showit_filtered.csv";
    boolean isStartPickerChoosed = false;
    boolean isEndPickerChoosed = false;

    LocalDate startDate;
    LocalDate endDate;

    private ObservableList<power> getDataFromCSV1() {


        ObservableList<power> data = FXCollections.observableArrayList();

        // 从 CSV 文件中读取数据并加载到数据集合中
        try (Reader reader = new FileReader(sourceFilePath);
             CSVParser csvParser = new CSVParser(reader, CSVFormat.DEFAULT.withHeader())) {

            for (CSVRecord csvRecord : csvParser) {
                String time = csvRecord.get("Time");
                double power1 = Double.parseDouble(csvRecord.get("Power1"));
                data.add(new power(time, power1));
            }
        } catch (IOException e) {
            e.printStackTrace();
        }

        return data;
    }

    public void initialize() {
        // 绑定 TableColumn 与 power 类的属性
        Column1.setCellValueFactory(new PropertyValueFactory<>("Time"));
        Column2.setCellValueFactory(new PropertyValueFactory<>("Power1"));
        // 绑定其他列和属性
        TableColumn<power, String> Column1 = new TableColumn<>("Time");
        TableColumn<power, String> Column2 = new TableColumn<>("Power1");

        // 加载数据到 TableView 的数据模型
        Datadaoru.setItems(method3());
        powerFilePath = sourceFilePath;

        startDate = LocalDate.from(Application1.getEarliestTime());
        endDate = LocalDate.from(Application1.getLatestTime());

        Button button = new Button("点击按钮");
        button.setOnAction(event -> {
            endDatePicked();
        });

    }

    //筛选时间
    public void method2() {
        if (isStartPickerChoosed)
            startDate = DatePickerkaishi1.getValue();
        if (isEndPickerChoosed)
            endDate = DatePickerjieshu2.getValue();
        DateTimeFormatter formatter = DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm:ss");

        LocalDateTime kaishi1 = LocalDateTime.of(startDate, LocalTime.MIN);
        LocalDateTime jieshu2 = LocalDateTime.of(endDate, LocalTime.MAX);
        //读取原始 CSV 文件并处理数据
        try (CSVReader reader = new CSVReader(new FileReader(sourceFilePath));
             CSVWriter writer = new CSVWriter(new FileWriter(filteredFilePath))) {
            String[] header = reader.readNext();
            if (header != null) {
                writer.writeNext(header);
            }
            String[] nextLine;
            while ((nextLine = reader.readNext()) != null) {
                if (nextLine.length < 2) {
                    continue;
                }
                LocalDateTime dateTime = LocalDateTime.parse(nextLine[0], formatter);
                if ((!isStartPickerChoosed || !dateTime.isBefore(kaishi1)) && (!isEndPickerChoosed || !dateTime.isAfter(jieshu2))) {
                    writer.writeNext(nextLine);
                }
            }
            powerFilePath = filteredFilePath;
        } catch (CsvValidationException | IOException ex) {
            throw new RuntimeException(ex);
        }

        // 创建并写入新的 CSV 文件
    }

    //呈现数据至tableview
    private ObservableList<power> method3() {
        ObservableList<power> data = FXCollections.observableArrayList();
        // 从 CSV 文件中读取数据并加载到数据集合中

        try (Reader reader = new FileReader(powerFilePath);
             CSVParser csvParser = new CSVParser(reader, CSVFormat.DEFAULT.withHeader())) {

            for (CSVRecord csvRecord : csvParser) {
                String time = csvRecord.get("Time");
                double power1 = Double.parseDouble(csvRecord.get("Power1"));
                data.add(new power(time, power1));
            }
        } catch (IOException e) {
            e.printStackTrace();
        }
        Datadaoru.setItems(data);

        return data;
    }

    @FXML
    public void handleToggleChartButton(ActionEvent event) {
        // 创建一个新的舞台（弹窗）
        areaChart.setVisible(true);
        Stage stage = new Stage();
        stage.setTitle("Chart"); // 设置弹窗标题

        // 创建一个布局，并将图表添加到布局中
        StackPane layout = new StackPane();
        layout.getChildren().add(areaChart);

        // 创建一个场景，并将布局作为场景的根节点
        Scene scene = new Scene(layout, 400, 300);
        stage.setScene(scene);

        // 清除先前的数据
        areaChart.getData().clear();

        // 获取新的数据
        ObservableList<power> data = Datadaoru.getItems();

        // 创建新的数据序列
        XYChart.Series<String, Number> series = new XYChart.Series<>();
        series.setName("电力负荷预测量");

        // 将新数据添加到数据序列中
        for (power point : data) {
            series.getData().add(new XYChart.Data<>(point.getXValue(), point.getYValue()));
        }

        // 设置AreaChart的数据序列
        areaChart.getData().add(series);
        // 显示弹窗
        stage.show();
    }
}
