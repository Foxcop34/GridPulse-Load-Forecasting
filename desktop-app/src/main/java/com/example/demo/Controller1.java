package com.example.demo;

import java.io.*;
import java.net.URL;
import java.time.LocalDateTime;
import java.util.ResourceBundle;
import javafx.collections.FXCollections;
import javafx.collections.ObservableList;
import javafx.fxml.FXML;
import javafx.fxml.FXMLLoader;
import javafx.scene.control.cell.PropertyValueFactory;
import javafx.scene.control.*;
import javafx.scene.control.TableColumn;
import javafx.scene.control.TableView;
import javafx.scene.Parent;
import javafx.scene.Scene;
import javafx.stage.FileChooser;
import javafx.stage.Window;
import javafx.stage.Stage;
import java.text.SimpleDateFormat;
import java.util.Date;
import org.apache.commons.csv.CSVFormat;
import org.apache.commons.csv.CSVParser;
import org.apache.commons.csv.CSVRecord;

public class Controller1 {

    @FXML
    private Label startTime;
    @FXML
    private ResourceBundle resources;

    @FXML
    private URL location;

    @FXML
    private Button databaseIn;
    @FXML
    public Button startP;

    private ToggleGroup selectToggleGroup;

    @FXML
    private TableView<filelist> filedatas;
    @FXML
    public TableColumn<filelist, RadioButton> selectColumn;
    @FXML
    public TableColumn<filelist, Button> deleteColumn;
    @FXML
    private TableColumn<filelist, String> nameColumn;
    @FXML
    private TableColumn<filelist, String> pathColumn;
    @FXML
    private TableColumn<filelist, String> dateColumn;
    public static String powerFilePath = null;

    public void initialize() {
        nameColumn.setCellValueFactory(new PropertyValueFactory<>("fileName"));
        pathColumn.setCellValueFactory(new PropertyValueFactory<>("filePath"));
        dateColumn.setCellValueFactory(new PropertyValueFactory<>("importDate"));
        filedatas.setItems(getDataFromCSV());
        selectToggleGroup = new ToggleGroup();
        deleteColumn.setCellFactory(column -> {
            return new TableCell<filelist, Button>() {
                private final Button deleteButton = new Button("删除");
                {
                    deleteButton.setOnAction(event -> {
                        com.example.demo.CSVWriteAndRead.fileDeleter(getIndex());
                        filedatas.setItems(getDataFromCSV());
                        System.out.println("delButton clicked for row " + getIndex());
                    });
                }
                @Override
                protected void updateItem(Button item, boolean empty) {
                    super.updateItem(item, empty);

                    if (empty) {
                        setGraphic(null);
                    } else {
                        setGraphic(deleteButton);
                    }
                }
            };
        });

        selectColumn.setCellFactory(column -> {
            return new TableCell<filelist, RadioButton>() {
                private final RadioButton selectButton = new RadioButton("");
                {
                    selectButton.setOnAction(event -> {
                        powerFilePath = CSVWriteAndRead.getFilePath(getIndex());
                        System.out.println("selectButton clicked for row " + getIndex());
                        System.out.print(powerFilePath);
                        CSVWriteAndRead.TXTWriter(powerFilePath);
                        Application1.getStartTime();
                        LocalDateTime closestFutureTime = Application1.getLatestTime();
                        startTime.setText(closestFutureTime.toString());
                    });
                }
                @Override
                protected void updateItem(RadioButton item, boolean empty) {
                    super.updateItem(item, empty);

                    if (empty) {
                        setGraphic(null);
                    } else {
                        setGraphic(selectButton);
                        (selectButton).setToggleGroup(selectToggleGroup);
                    }
                }
            };
        });
    }

    public ObservableList<filelist> getDataFromCSV() {
        ObservableList<filelist> data = FXCollections.observableArrayList();
        try (Reader reader = new FileReader(CSVWriteAndRead.filedataPath);
             CSVParser csvParser = new CSVParser(reader, CSVFormat.DEFAULT.withHeader())) {

            for (CSVRecord csvRecord : csvParser) {
                String fileName = csvRecord.get("fileName");
                String filePath = csvRecord.get("filePath");
                String importDate = csvRecord.get("importDate");
                data.add(new filelist(fileName, filePath, importDate));
            }
        } catch (IOException e) {
            e.printStackTrace();
        }
        return data;
    }

    @FXML
    public void dbInClick(javafx.event.ActionEvent actionEvent) {
        FileChooser fileChooser = new FileChooser();
        fileChooser.setTitle("选择文件");
        FileChooser.ExtensionFilter extFilter5 = new FileChooser.ExtensionFilter("Text files (*.CSV)", "*.CSV");
        fileChooser.getExtensionFilters().addAll(extFilter5);

        Window filechooserStage = null;
        File selectedFile = fileChooser.showOpenDialog(filechooserStage);

        if (selectedFile != null) {
            String fileName = selectedFile.getName();
            String filePath = selectedFile.getAbsolutePath();
            Date date = new Date();
            SimpleDateFormat df = new SimpleDateFormat("yyyy-MM-dd");
            String importDate = df.format(date);

            CSVWriteAndRead writeFileData = new CSVWriteAndRead();
            writeFileData.fileAdder(fileName, filePath, importDate);
            filedatas.setItems(getDataFromCSV());
        }
    }

    @FXML
    public void startPreview(javafx.event.ActionEvent actionEvent) {
        System.out.print("just a test this button actually works wow what else do you expect");
        try {
            // 定义 Python 解释器与脚本路径（可通过环境变量 PYTHON_BIN 覆盖）
            String pythonInterpreterPath = System.getenv().getOrDefault("PYTHON_BIN", "python3");
            String pythonScriptPath = "../ml/conv_lstm_forecast.py";

            // 创建 ProcessBuilder 对象
            ProcessBuilder pb = new ProcessBuilder(pythonInterpreterPath, pythonScriptPath);
            pb.redirectErrorStream(true);

            // 启动进程并执行命令
            Process process = pb.start();

            // 读取进程的输出流
            BufferedReader reader = new BufferedReader(new InputStreamReader(process.getInputStream()));
            String line;
            while ((line = reader.readLine()) != null) {
                System.out.println(line);
            }

            // 等待进程执行完毕
            int exitCode = process.waitFor();

            System.out.println("Exit Code: " + exitCode);
        } catch (IOException | InterruptedException e) {
            e.printStackTrace();
        }
        try {
            FXMLLoader loader = new FXMLLoader(getClass().getResource("page2.fxml"));
            Parent root = loader.load();
            Stage stage = new Stage();
            stage.setScene(new Scene(root));
            stage.show();
        } catch (IOException e) {
            e.printStackTrace();
        }
    }
}
