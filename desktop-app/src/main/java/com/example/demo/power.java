package com.example.demo;


import javafx.scene.control.TableColumn;
import javafx.scene.control.cell.PropertyValueFactory;

public class power {
    private String time;
    private Double power1;

    public power(String time, double power1) {
        this.time = time;
        this.power1 = power1;}
    public String getTime() {
        return time;
    }
    public Double getPower1() {
        return power1;
    }
    public void setTime(String time) {
        this.time = time;
    }
    public void setPower1(Double power1) {
        this.power1 = power1;
    }


    public String getXValue() {
        return time;
    }
    public Double getYValue() {
        return power1;
    }
    // 省略其他代码和 getter/setter 方法
}

