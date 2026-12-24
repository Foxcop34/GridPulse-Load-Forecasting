package com.example.demo;
import javafx.application.Application;
import javafx.fxml.FXMLLoader;
import javafx.scene.Scene;
import javafx.scene.control.Alert;
import javafx.stage.Stage;
import java.io.FileReader;
import java.io.IOException;
import java.time.LocalDateTime;
import java.time.LocalTime;
import java.time.format.DateTimeFormatter;
import org.apache.commons.csv.*;

public class Application1 extends Application {
    @Override
    public void start(Stage stage) throws IOException {
        FXMLLoader fxmlLoader = new FXMLLoader(Application1.class.getResource("page1.fxml"));
        Scene scene = new Scene(fxmlLoader.load(), 800, 600);
        stage.setTitle("负荷预测软件");
        stage.setScene(scene);
        stage.setFullScreen(false);
        stage.show();
    }
    static LocalDateTime earliestTime = null;

    static LocalDateTime closestFutureTime = null;

    public static void getStartTime() {
        int timeColumnIndex = 0;
        System.out.println("work");
        try (FileReader fileReader = new FileReader(Controller1.powerFilePath);
             CSVParser csvParser = new CSVParser(fileReader, CSVFormat.DEFAULT)) {

            // 初始化最接近未来时间的变量
            closestFutureTime = null;
            earliestTime = null;

            // 遍历CSV文件中的每一行记录
            for (CSVRecord record : csvParser) {
                // 获取时间列的值
                String timeValue = record.get(timeColumnIndex);
                // 检查时间格式是否正确
                if (isTimeFormat(timeValue)) {
                    // 将字符串解析为时间对象
                    LocalDateTime currentDateTime = LocalDateTime.parse(timeValue, DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm:ss"));

                    // 判断时间是否是未来时间，并更新最接近未来时间的变量
                    if (closestFutureTime == null || currentDateTime.isAfter(closestFutureTime)) {
                        closestFutureTime = currentDateTime;
                        System.out.println(timeValue);
                    }
                    if (earliestTime == null || currentDateTime.isBefore(earliestTime)) {
                        earliestTime = currentDateTime;
                        System.out.println(timeValue);
                    }
                }
            }
            if (closestFutureTime == null)
                popupWrongTime();
            // 打印最末尾时间的值
            System.out.println("Closest future time: " + closestFutureTime);
        } catch (IOException e) {
            e.printStackTrace();
        }

    }
    public static LocalDateTime getEarliestTime(){
        return earliestTime;
    }
    public static LocalDateTime getLatestTime(){
        return closestFutureTime;
    }

    //时间格式错误弹窗
    public static void popupWrongTime() {
        Alert alert = new Alert(Alert.AlertType.INFORMATION);
        alert.setTitle("timeFormatError");
        alert.setHeaderText("请确认导入文件的时间位于第一列且格式正确：yyyy-MM-dd HH:mm:ss");
        alert.showAndWait();
    }

    //检查时间格式
    public static boolean isTimeFormat(String time) {
        try {
            LocalTime.parse(time, DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm:ss"));System.out.println("true");
            return true;
        } catch (Exception e) {
            System.out.println("false");
            return false;
        }
    }



    public static void main(String[] args) {
        launch();
    }}