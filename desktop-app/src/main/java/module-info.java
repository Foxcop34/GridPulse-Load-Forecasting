module com.example.demo {
    requires javafx.controls;
    requires javafx.fxml;
    requires org.apache.commons.csv;
    requires java.desktop;
    requires javafx.graphics;
    requires javafx.base;
    requires com.opencsv;
    opens com.example.demo to javafx.fxml;

    exports com.example.demo;
}